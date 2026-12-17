#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
macOS 原生菜单栏状态图标 + 豆包风零抢焦点实时流式悬浮胶囊 (HUD)
纯 PyObjC AppKit 实现，无任何重型第三方依赖。

核心设计约束：
1. 悬浮胶囊继承 NSPanel，重写 canBecomeKeyWindow / canBecomeMainWindow 恒返回 False，
   配合 NSWindowStyleMaskNonactivatingPanel + ignoresMouseEvents=True + orderFrontRegardless()，
   绝对不抢占当前编辑窗口焦点。
2. 所有 AppKit 调用严格在主线程执行（跨线程经 PyObjCTools.AppHelper.callAfter 调度）。
3. 音频回调仅原子读取浮点 RMS，主线程 20Hz NSTimer 驱动 10 柱声波电平条与单调秒表刷新，
   不在音频锁内触碰任何 UI 对象。
4. 全图标采用 macOS 原生 SF Symbols，禁用 Emoji 图标与冗余副标题小字。
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import AppKit
import Foundation
import Quartz
import objc
from PyObjCTools import AppHelper

STD_MODIFIER_MASK: int = int(
    Quartz.kCGEventFlagMaskControl
    | Quartz.kCGEventFlagMaskAlternate
    | Quartz.kCGEventFlagMaskShift
    | Quartz.kCGEventFlagMaskCommand
)

MODIFIER_KEYCODES: frozenset[int] = frozenset({61, 58, 54, 55, 62, 59, 60, 56, 63, 57})

HOTKEY_NAMES: dict[int, str] = {
    # 修饰键与锁定键
    61: "右 Option",
    58: "左 Option",
    54: "右 Command",
    55: "左 Command",
    62: "右 Control",
    59: "左 Control",
    60: "右 Shift",
    56: "左 Shift",
    63: "Fn",
    57: "Caps Lock",
    # 功能键 F1 ~ F20
    122: "F1",
    120: "F2",
    99: "F3",
    118: "F4",
    96: "F5",
    97: "F6",
    98: "F7",
    100: "F8",
    101: "F9",
    109: "F10",
    103: "F11",
    111: "F12",
    105: "F13",
    107: "F14",
    113: "F15",
    106: "F16",
    64: "F17",
    79: "F18",
    80: "F19",
    90: "F20",
    # 常用控制键与导航键
    49: "Space",
    36: "Return",
    76: "Enter",
    48: "Tab",
    51: "Delete",
    117: "Forward Delete",
    53: "Esc",
    115: "Home",
    119: "End",
    116: "Page Up",
    121: "Page Down",
    123: "←",
    124: "→",
    125: "↓",
    126: "↑",
    # 字母键 A ~ Z
    0: "A",
    11: "B",
    8: "C",
    2: "D",
    14: "E",
    3: "F",
    5: "G",
    4: "H",
    34: "I",
    38: "J",
    40: "K",
    37: "L",
    46: "M",
    45: "N",
    31: "O",
    35: "P",
    12: "Q",
    15: "R",
    1: "S",
    17: "T",
    32: "U",
    9: "V",
    13: "W",
    7: "X",
    16: "Y",
    6: "Z",
    # 顶部数字与符号键
    29: "0",
    18: "1",
    19: "2",
    20: "3",
    21: "4",
    23: "5",
    22: "6",
    26: "7",
    28: "8",
    25: "9",
    50: "`",
    10: "§",
    27: "-",
    24: "=",
    33: "[",
    30: "]",
    42: "\\",
    41: ";",
    39: "'",
    43: ",",
    47: ".",
    44: "/",
    # 小键盘
    82: "Num 0",
    83: "Num 1",
    84: "Num 2",
    85: "Num 3",
    86: "Num 4",
    87: "Num 5",
    88: "Num 6",
    89: "Num 7",
    91: "Num 8",
    92: "Num 9",
    65: "Num .",
    67: "Num *",
    69: "Num +",
    71: "Num Clear",
    75: "Num /",
    78: "Num -",
    81: "Num =",
}

LANGUAGE_OPTIONS: tuple[tuple[str | None, str, str], ...] = (
    (None, "自动中英混输", "中英混输"),
    ("zh", "简体中文", "中文"),
    ("en", "English", "EN"),
    ("yue", "粤语", "粤语"),
    ("ja", "日本語", "日本語"),
    ("ko", "한국어", "한국어"),
)


def normalize_hotkey_modifiers(flags: int) -> int:
    return int(flags) & STD_MODIFIER_MASK


def hotkey_label(keycode: int, modifiers: int = 0) -> str:
    kc = int(keycode)
    mods = normalize_hotkey_modifiers(int(modifiers))
    base = HOTKEY_NAMES.get(kc, f"Key {kc}")
    if mods == 0 or kc in MODIFIER_KEYCODES:
        return base
    parts: list[str] = []
    if mods & int(Quartz.kCGEventFlagMaskControl):
        parts.append("Control")
    if mods & int(Quartz.kCGEventFlagMaskAlternate):
        parts.append("Option")
    if mods & int(Quartz.kCGEventFlagMaskShift):
        parts.append("Shift")
    if mods & int(Quartz.kCGEventFlagMaskCommand):
        parts.append("Command")
    parts.append(base)
    return " + ".join(parts)


def language_badge_label(lang: str | None) -> str:
    norm = (lang or "").strip().lower() or None
    for code, _menu_name, badge in LANGUAGE_OPTIONS:
        if code == norm:
            return badge
    return "中英混输"


def language_menu_label(lang: str | None) -> str:
    norm = (lang or "").strip().lower() or None
    for code, menu_name, _badge in LANGUAGE_OPTIONS:
        if code == norm:
            return menu_name
    return "自动中英混输"


def _format_stopwatch(seconds: float) -> str:
    sec = max(0, int(seconds))
    mins = sec // 60
    rem = sec % 60
    return f"{mins:02d}:{rem:02d}"


def _tail_clip_for_live_display(text: str, max_chars: int = 86) -> str:
    """长语音实时流式展示时优先保留末尾最新内容，防止超出 3 行看不到刚说出的词。"""
    clean = " ".join((text or "").splitlines()).strip()
    if len(clean) <= max_chars:
        return clean
    return "…" + clean[-(max_chars - 1) :]


def _on_main(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """确保任何 AppKit 调用都在主线程执行。"""
    if Foundation.NSThread.isMainThread():
        fn(*args, **kwargs)
    else:
        AppHelper.callAfter(fn, *args, **kwargs)


def _rgba(r: float, g: float, b: float, a: float = 1.0) -> Any:
    return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, a)


def make_symbol_image(
    symbol_name: str,
    *,
    point_size: float = 14.5,
    weight: Any = None,
    color: Any | None = None,
    template: bool = True,
) -> Any | None:
    """构建 macOS 原生 SF Symbol 图像，失败返回 None。"""
    try:
        img = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            symbol_name, None
        )
        if img is None:
            return None
        w = weight if weight is not None else AppKit.NSFontWeightMedium
        cfg = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
            point_size, w
        )
        if color is not None and not template:
            palette = AppKit.NSImageSymbolConfiguration.configurationWithPaletteColors_(
                [color]
            )
            cfg = cfg.configurationByApplyingConfiguration_(palette)
        rendered = img.imageWithSymbolConfiguration_(cfg) or img
        rendered.setTemplate_(bool(template))
        return rendered
    except Exception:
        return None


class NonActivatingHUDPanel(AppKit.NSPanel):
    """绝对不抢占键盘/窗口焦点的悬浮胶囊面板。"""

    def canBecomeKeyWindow(self) -> bool:
        return False

    def canBecomeMainWindow(self) -> bool:
        return False


class StatusBadgeView(AppKit.NSView):
    """左侧圆形状态指示器（录音呼吸红点 / 全文自检蓝紫脉冲 / 绿色对勾 / 琥珀警告 / 加载态）。"""

    def initWithFrame_(self, frame):
        self = objc.super(StatusBadgeView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._mode = "idle"
        self._phase = 0.0
        return self

    def setMode_(self, mode: str) -> None:
        self._mode = mode
        self.setNeedsDisplay_(True)

    def setPhase_(self, phase: float) -> None:
        self._phase = phase
        self.setNeedsDisplay_(True)

    def drawRect_(self, dirtyRect) -> None:
        bounds = self.bounds()
        cx = bounds.size.width * 0.5
        cy = bounds.size.height * 0.5
        mode = self._mode
        pulse = 0.5 + 0.5 * math.sin(self._phase)

        if mode == "recording":
            outer_r = 6.8 + 2.3 * pulse
            _rgba(1.0, 0.28, 0.24, 0.22 + 0.18 * pulse).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
            ).fill()
            inner_r = 4.8
            _rgba(1.0, 0.27, 0.23, 1.0).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
            ).fill()

        elif mode == "checking":
            # 蓝紫双层柔和脉冲点
            outer_r = 7.2 + 2.1 * pulse
            _rgba(0.47, 0.44, 1.0, 0.24 + 0.20 * pulse).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
            ).fill()
            inner_r = 4.9
            _rgba(0.54, 0.52, 1.0, 0.98).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
            ).fill()

        elif mode == "transcribing":
            outer_r = 7.2 + 1.8 * pulse
            _rgba(0.26, 0.64, 1.0, 0.24 + 0.16 * pulse).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
            ).fill()
            inner_r = 4.8
            _rgba(0.36, 0.72, 1.0, 0.98).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
            ).fill()

        elif mode == "result":
            r = 8.4
            _rgba(0.16, 0.80, 0.46, 0.96).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - r, cy - r, r * 2, r * 2)
            ).fill()
            check = AppKit.NSBezierPath.bezierPath()
            check.setLineWidth_(2.0)
            check.setLineCapStyle_(AppKit.NSLineCapStyleRound)
            check.setLineJoinStyle_(AppKit.NSLineJoinStyleRound)
            check.moveToPoint_(Foundation.NSMakePoint(cx - 3.6, cy + 0.1))
            check.lineToPoint_(Foundation.NSMakePoint(cx - 1.0, cy - 2.6))
            check.lineToPoint_(Foundation.NSMakePoint(cx + 4.0, cy + 2.8))
            _rgba(1.0, 1.0, 1.0, 1.0).setStroke()
            check.stroke()

        elif mode == "warning":
            r = 8.4
            _rgba(1.0, 0.62, 0.08, 0.96).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - r, cy - r, r * 2, r * 2)
            ).fill()
            bar = AppKit.NSBezierPath.bezierPath()
            bar.setLineWidth_(2.0)
            bar.setLineCapStyle_(AppKit.NSLineCapStyleRound)
            bar.moveToPoint_(Foundation.NSMakePoint(cx, cy + 3.6))
            bar.lineToPoint_(Foundation.NSMakePoint(cx, cy - 0.8))
            _rgba(0.10, 0.10, 0.12, 1.0).setStroke()
            bar.stroke()
            dot_r = 1.2
            _rgba(0.10, 0.10, 0.12, 1.0).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - dot_r, cy - 4.7, dot_r * 2, dot_r * 2)
            ).fill()

        elif mode == "loading":
            outer_r = 7.0 + 1.8 * pulse
            _rgba(0.39, 0.82, 1.0, 0.25 + 0.15 * pulse).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
            ).fill()
            inner_r = 4.6
            _rgba(0.39, 0.82, 1.0, 0.95).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                Foundation.NSMakeRect(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
            ).fill()


class LevelMeterView(AppKit.NSView):
    """20Hz 紧凑 10 柱实时声波电平条（对称圆角柱，主线程无锁驱动）。"""

    BAR_COUNT = 10
    _ENVELOPE = (0.48, 0.66, 0.84, 0.96, 1.0, 1.0, 0.96, 0.84, 0.66, 0.48)

    def initWithFrame_(self, frame):
        self = objc.super(LevelMeterView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._levels = [0.0] * self.BAR_COUNT
        return self

    def resetLevels(self) -> None:
        self._levels = [0.0] * self.BAR_COUNT
        self.setNeedsDisplay_(True)

    def setDirectLevels_(self, levels: list[float]) -> None:
        arr = [max(0.0, min(1.0, float(x))) for x in (levels or [])]
        if len(arr) < self.BAR_COUNT:
            arr.extend([0.0] * (self.BAR_COUNT - len(arr)))
        self._levels = arr[: self.BAR_COUNT]
        self.setNeedsDisplay_(True)

    def pushLevel_phase_(self, level: float, phase: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        new_levels: list[float] = []
        for idx in range(self.BAR_COUNT):
            prev = self._levels[idx]
            wave = 0.72 + 0.28 * math.sin(phase * 1.95 + idx * 0.78)
            target = min(1.0, clamped * self._ENVELOPE[idx] * wave)
            alpha = 0.60 if target >= prev else 0.28
            new_levels.append(prev + (target - prev) * alpha)
        self._levels = new_levels
        self.setNeedsDisplay_(True)

    def drawRect_(self, dirtyRect) -> None:
        bounds = self.bounds()
        w = bounds.size.width
        h = bounds.size.height
        count = self.BAR_COUNT
        bar_w = 2.8
        gap = max(2.0, (w - count * bar_w) / max(1, count - 1))
        total_w = count * bar_w + (count - 1) * gap
        start_x = (w - total_w) * 0.5
        max_bar_h = max(4.0, h - 3.0)
        min_bar_h = 3.2
        cy = h * 0.5

        for idx, lv in enumerate(self._levels):
            bar_h = min_bar_h + (max_bar_h - min_bar_h) * lv
            x = start_x + idx * (bar_w + gap)
            y = cy - bar_h * 0.5
            if lv > 0.06:
                _rgba(1.0, 0.36 + 0.20 * lv, 0.36, 0.88 + 0.12 * lv).setFill()
            else:
                _rgba(1.0, 1.0, 1.0, 0.26).setFill()
            path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                Foundation.NSMakeRect(x, y, bar_w, bar_h),
                bar_w * 0.5,
                bar_w * 0.5,
            )
            path.fill()


class CapsuleTagView(AppKit.NSView):
    """紧凑圆角胶囊徽标（语种标识 / 自检中 / 已自动更正）。"""

    def initWithFrame_(self, frame):
        self = objc.super(CapsuleTagView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._text = ""
        self._bg_color = _rgba(1.0, 1.0, 1.0, 0.14)
        self._border_color = _rgba(1.0, 1.0, 1.0, 0.18)
        self._text_color = _rgba(1.0, 1.0, 1.0, 0.92)
        self._font = AppKit.NSFont.systemFontOfSize_weight_(11.0, AppKit.NSFontWeightSemibold)
        return self

    def configureText_bg_border_fg_(self, text: str, bg, border, fg) -> float:
        self._text = str(text or "")
        self._bg_color = bg
        self._border_color = border
        self._text_color = fg
        attrs = {AppKit.NSFontAttributeName: self._font}
        sz = Foundation.NSString.stringWithString_(self._text).sizeWithAttributes_(attrs)
        needed_w = math.ceil(float(sz.width)) + 16.0
        self.setNeedsDisplay_(True)
        return max(38.0, needed_w)

    def drawRect_(self, dirtyRect) -> None:
        if not self._text:
            return
        bounds = self.bounds()
        inset = Foundation.NSInsetRect(bounds, 0.5, 0.5)
        radius = inset.size.height * 0.5
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            inset, radius, radius
        )
        self._bg_color.setFill()
        path.fill()
        if self._border_color is not None:
            path.setLineWidth_(0.8)
            self._border_color.setStroke()
            path.stroke()

        attrs = {
            AppKit.NSFontAttributeName: self._font,
            AppKit.NSForegroundColorAttributeName: self._text_color,
        }
        ns_str = Foundation.NSString.stringWithString_(self._text)
        sz = ns_str.sizeWithAttributes_(attrs)
        tx = (bounds.size.width - sz.width) * 0.5
        ty = (bounds.size.height - sz.height) * 0.5 - 0.5
        ns_str.drawAtPoint_withAttributes_(Foundation.NSMakePoint(tx, ty), attrs)


class _AppBridge(Foundation.NSObject):
    """承接 AppKit delegate、菜单动作与 NSTimer 回调的强引用桥接对象。"""

    def initWithOwner_(self, owner):
        self = objc.super(_AppBridge, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def applicationWillTerminate_(self, notification) -> None:
        self._owner._handle_app_will_terminate()

    def menuNeedsUpdate_(self, menu) -> None:
        self._owner._populate_menu(menu)

    def onTickTimer_(self, timer) -> None:
        self._owner._handle_tick()

    def onAnimTimer_(self, timer) -> None:
        self._owner._handle_anim_tick()

    def onHideTimer_(self, timer) -> None:
        self._owner._handle_hide_timer(timer)

    def onOpenSettings_(self, sender) -> None:
        self._owner._invoke_cb("on_open_settings")

    def onSelectLanguage_(self, sender) -> None:
        val = sender.representedObject()
        lang_code = None if (val is None or str(val) == "__auto__") else str(val)
        self._owner._invoke_cb("on_set_language", lang_code)

    def onSelectHold_(self, sender) -> None:
        self._owner._invoke_cb("on_set_trigger_mode", "hold")

    def onSelectToggle_(self, sender) -> None:
        self._owner._invoke_cb("on_set_trigger_mode", "toggle")

    def onSelectDeliveryMode_(self, sender) -> None:
        val = sender.representedObject()
        if val:
            self._owner._invoke_cb("on_set_delivery_mode", str(val))

    def onToggleLLM_(self, sender) -> None:
        self._owner._invoke_cb("on_toggle_llm")

    def onToggleScreenContext_(self, sender) -> None:
        self._owner._invoke_cb("on_toggle_screen_context")

    def onOpenVocab_(self, sender) -> None:
        self._owner._invoke_cb("on_open_vocab")

    def onTrainPersonal_(self, sender) -> None:
        self._owner._invoke_cb("on_train_personal")

    def onCopyHistory_(self, sender) -> None:
        text = sender.representedObject()
        if text:
            self._owner._invoke_cb("on_copy_history", str(text))

    def onOpenLog_(self, sender) -> None:
        self._owner._invoke_cb("on_open_log")

    def onRestartService_(self, sender) -> None:
        self._owner._invoke_cb("on_restart")

    def onQuitService_(self, sender) -> None:
        self._owner._invoke_cb("on_quit")


class VoiceInputUI:
    """macOS 菜单栏状态图标 + 豆包风实时流式零抢焦点悬浮胶囊总控。"""

    def __init__(
        self,
        *,
        get_state: Callable[[], dict[str, Any]],
        on_open_settings: Callable[[], None] | None = None,
        on_set_language: Callable[[str | None], None] | None = None,
        on_set_trigger_mode: Callable[[str], None] | None = None,
        on_set_delivery_mode: Callable[[str], None] | None = None,
        on_toggle_llm: Callable[[], None] | None = None,
        on_toggle_screen_context: Callable[[], None] | None = None,
        on_open_vocab: Callable[[], None] | None = None,
        on_train_personal: Callable[[], None] | None = None,
        on_copy_history: Callable[[str], None] | None = None,
        on_open_log: Callable[[], None] | None = None,
        on_restart: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
        on_tick: Callable[[], None] | None = None,
        on_will_terminate: Callable[[], None] | None = None,
        get_audio_rms: Callable[[], float] | None = None,
        hud_enabled: bool = True,
        create_status_bar: bool = True,
    ) -> None:
        self._get_state = get_state
        self._get_audio_rms = get_audio_rms
        self._callbacks: dict[str, Callable[..., Any] | None] = {
            "on_open_settings": on_open_settings,
            "on_set_language": on_set_language,
            "on_set_trigger_mode": on_set_trigger_mode,
            "on_set_delivery_mode": on_set_delivery_mode,
            "on_toggle_llm": on_toggle_llm,
            "on_toggle_screen_context": on_toggle_screen_context,
            "on_open_vocab": on_open_vocab,
            "on_train_personal": on_train_personal,
            "on_copy_history": on_copy_history,
            "on_open_log": on_open_log,
            "on_restart": on_restart,
            "on_quit": on_quit,
            "on_tick": on_tick,
            "on_will_terminate": on_will_terminate,
        }

        self._hud_enabled = bool(hud_enabled)
        self._status = "loading"
        self._hud_state = "idle"
        self._latest_rms = 0.0
        self._anim_phase = 0.0
        self._rec_start_mono = 0.0
        self._rec_lang_label = "中英混输"
        self._rec_partial_text = ""
        self._rec_elapsed_override: float | None = None
        self._hide_token = 0
        self._hide_timer = None
        self._anim_timer = None
        self._tick_timer = None
        self._status_item = None
        self._menu = None
        self._icons: dict[str, tuple[Any | None, str]] = {}

        # Accessory 应用策略（不占 Dock、绝不切走前台焦点）
        self._app = AppKit.NSApplication.sharedApplication()
        self._app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

        self._bridge = _AppBridge.alloc().initWithOwner_(self)
        self._app.setDelegate_(self._bridge)

        self._build_icons()
        self._build_hud_panel()
        if create_status_bar:
            self._build_status_bar()
        self._start_tick_timer()

    def _invoke_cb(self, name: str, *args: Any) -> None:
        cb = self._callbacks.get(name)
        if cb is not None:
            try:
                cb(*args)
            except Exception as e:
                print(f"UI callback {name} err: {e}", flush=True)

    def _build_icons(self) -> None:
        self._icons = {
            "loading": (
                make_symbol_image("hourglass", point_size=14.0, template=True),
                "加载中",
            ),
            "needs_permission": (
                make_symbol_image(
                    "exclamationmark.shield.fill",
                    point_size=14.5,
                    color=AppKit.NSColor.systemOrangeColor(),
                    template=False,
                ),
                "待授权",
            ),
            "ready": (
                make_symbol_image("mic.fill", point_size=14.5, template=True),
                "语音",
            ),
            "recording": (
                make_symbol_image(
                    "record.circle.fill",
                    point_size=15.0,
                    color=AppKit.NSColor.systemRedColor(),
                    template=False,
                ),
                "录音",
            ),
            "checking": (
                make_symbol_image(
                    "sparkles",
                    point_size=14.5,
                    color=_rgba(0.50, 0.48, 1.0, 1.0),
                    template=False,
                ),
                "自检",
            ),
            "transcribing": (
                make_symbol_image(
                    "waveform.circle.fill",
                    point_size=15.0,
                    color=AppKit.NSColor.systemBlueColor(),
                    template=False,
                ),
                "识别",
            ),
        }

    def _build_status_bar(self) -> None:
        bar = AppKit.NSStatusBar.systemStatusBar()
        item = bar.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
        menu = AppKit.NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)
        menu.setDelegate_(self._bridge)
        item.setMenu_(menu)
        self._status_item = item
        self._menu = menu
        self._apply_status_bar_state("loading")

    def _build_hud_panel(self) -> None:
        init_rect = Foundation.NSMakeRect(0.0, 0.0, 420.0, 78.0)
        style = (
            AppKit.NSWindowStyleMaskBorderless
            | AppKit.NSWindowStyleMaskNonactivatingPanel
        )
        panel = NonActivatingHUDPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            init_rect,
            style,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setReleasedWhenClosed_(False)
        panel.setMovable_(False)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        # 豆包风深色毛玻璃圆角悬浮胶囊容器 + 深邃暗玻璃蒙层（保证在亮色壁纸上依然高对比通透）
        fx = AppKit.NSVisualEffectView.alloc().initWithFrame_(init_rect)
        fx.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        fx.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        fx.setState_(AppKit.NSVisualEffectStateActive)
        vibrant_dark = getattr(
            AppKit, "NSAppearanceNameVibrantDark", "NSAppearanceNameVibrantDark"
        )
        appearance = AppKit.NSAppearance.appearanceNamed_(vibrant_dark)
        if appearance is not None:
            fx.setAppearance_(appearance)
        fx.setWantsLayer_(True)
        layer = fx.layer()
        if layer is not None:
            layer.setCornerRadius_(20.0)
            layer.setMasksToBounds_(True)
            layer.setBorderWidth_(1.0)
            layer.setBorderColor_(_rgba(1.0, 1.0, 1.0, 0.18).CGColor())
        panel.setContentView_(fx)

        tint_view = AppKit.NSView.alloc().initWithFrame_(init_rect)
        tint_view.setWantsLayer_(True)
        if tint_view.layer() is not None:
            tint_view.layer().setBackgroundColor_(_rgba(0.06, 0.07, 0.10, 0.78).CGColor())
        fx.addSubview_(tint_view)

        # 左侧状态圆点
        badge = StatusBadgeView.alloc().initWithFrame_(
            Foundation.NSMakeRect(16.0, 46.0, 20.0, 20.0)
        )
        fx.addSubview_(badge)

        # 紧凑 10 柱声波电平条
        meter = LevelMeterView.alloc().initWithFrame_(
            Foundation.NSMakeRect(44.0, 46.0, 62.0, 20.0)
        )
        fx.addSubview_(meter)

        # 单调等宽秒表（录音态顶部，如 "00:04"）
        stopwatch = AppKit.NSTextField.labelWithString_("00:00")
        stopwatch.setEditable_(False)
        stopwatch.setSelectable_(False)
        stopwatch.setBezeled_(False)
        stopwatch.setDrawsBackground_(False)
        stopwatch.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.76))
        stopwatch.setFont_(
            AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(
                12.5, AppKit.NSFontWeightMedium
            )
        )
        stopwatch.setUsesSingleLineMode_(True)
        fx.addSubview_(stopwatch)

        # 右侧紧凑胶囊徽标（语种 / 自检中 / 已自动更正）
        pill = CapsuleTagView.alloc().initWithFrame_(
            Foundation.NSMakeRect(320.0, 46.0, 70.0, 20.0)
        )
        fx.addSubview_(pill)

        # 主文字区（实时流式文字 / 自检初稿 / 结果终稿，最多 3 行）
        primary = AppKit.NSTextField.wrappingLabelWithString_("")
        primary.setEditable_(False)
        primary.setSelectable_(False)
        primary.setBezeled_(False)
        primary.setDrawsBackground_(False)
        primary.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.96))
        primary.setFont_(
            AppKit.NSFont.systemFontOfSize_weight_(14.5, AppKit.NSFontWeightMedium)
        )
        primary.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        primary.setMaximumNumberOfLines_(3)
        if primary.cell() is not None:
            primary.cell().setWraps_(True)
            primary.cell().setTruncatesLastVisibleLine_(True)
        fx.addSubview_(primary)

        # 右侧耗时角标（如 "0.6s"）
        meta = AppKit.NSTextField.labelWithString_("")
        meta.setEditable_(False)
        meta.setSelectable_(False)
        meta.setBezeled_(False)
        meta.setDrawsBackground_(False)
        meta.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.62))
        meta.setFont_(
            AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(
                12.0, AppKit.NSFontWeightMedium
            )
        )
        meta.setAlignment_(AppKit.NSTextAlignmentRight)
        meta.setUsesSingleLineMode_(True)
        fx.addSubview_(meta)

        self._panel = panel
        self._fx = fx
        self._tint_view = tint_view
        self._badge = badge
        self._meter = meter
        self._stopwatch = stopwatch
        self._pill = pill
        self._primary = primary
        self._meta = meta

    def _start_tick_timer(self) -> None:
        timer = Foundation.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            0.25, self._bridge, "onTickTimer:", None, True
        )
        Foundation.NSRunLoop.mainRunLoop().addTimer_forMode_(
            timer, Foundation.NSRunLoopCommonModes
        )
        self._tick_timer = timer

    def _start_anim_timer(self) -> None:
        if self._anim_timer is not None:
            return
        timer = Foundation.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            0.05, self._bridge, "onAnimTimer:", None, True
        )
        Foundation.NSRunLoop.mainRunLoop().addTimer_forMode_(
            timer, Foundation.NSRunLoopCommonModes
        )
        self._anim_timer = timer

    def _stop_anim_timer(self) -> None:
        if self._anim_timer is not None:
            try:
                self._anim_timer.invalidate()
            except Exception:
                pass
            self._anim_timer = None

    def _cancel_hide_timer(self) -> None:
        self._hide_token += 1
        if self._hide_timer is not None:
            try:
                self._hide_timer.invalidate()
            except Exception:
                pass
            self._hide_timer = None

    def _schedule_auto_hide(self, delay: float) -> None:
        self._cancel_hide_timer()
        token = self._hide_token
        timer = Foundation.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            float(delay), self._bridge, "onHideTimer:", token, False
        )
        Foundation.NSRunLoop.mainRunLoop().addTimer_forMode_(
            timer, Foundation.NSRunLoopCommonModes
        )
        self._hide_timer = timer

    def _handle_hide_timer(self, timer) -> None:
        token = timer.userInfo()
        self._hide_timer = None
        try:
            matched = int(token) == self._hide_token
        except (TypeError, ValueError):
            matched = token == self._hide_token
        if matched:
            self._hide_hud_main()

    def _handle_tick(self) -> None:
        self._invoke_cb("on_tick")

    def _handle_anim_tick(self) -> None:
        self._anim_phase += 0.30
        if self._hud_state == "recording":
            rms = self._latest_rms
            if self._get_audio_rms is not None:
                try:
                    rms = float(self._get_audio_rms())
                except Exception:
                    rms = self._latest_rms
            if rms < 0.002:
                norm = 0.0
            else:
                norm = min(1.0, math.pow((rms - 0.002) / 0.11, 0.58))
            self._meter.pushLevel_phase_(norm, self._anim_phase)
            self._badge.setPhase_(self._anim_phase)
            if self._rec_elapsed_override is None and self._rec_start_mono > 0.0:
                elapsed = max(0.0, time.monotonic() - self._rec_start_mono)
                self._stopwatch.setStringValue_(_format_stopwatch(elapsed))
        elif self._hud_state in ("checking", "transcribing", "loading"):
            self._badge.setPhase_(self._anim_phase)
        else:
            self._stop_anim_timer()

    def _handle_app_will_terminate(self) -> None:
        self._cleanup_main()
        self._invoke_cb("on_will_terminate")

    def _target_screen(self) -> Any | None:
        screens = AppKit.NSScreen.screens()
        if not screens:
            return AppKit.NSScreen.mainScreen()
        mouse = AppKit.NSEvent.mouseLocation()
        for scr in screens:
            frame = scr.frame()
            if (
                frame.origin.x <= mouse.x <= frame.origin.x + frame.size.width
                and frame.origin.y <= mouse.y <= frame.origin.y + frame.size.height
            ):
                return scr
        return AppKit.NSScreen.mainScreen() or screens[0]

    def _position_and_show_panel(self, width: float, height: float) -> None:
        scr = self._target_screen()
        if scr is not None:
            frame = scr.frame()
            visible = scr.visibleFrame()
            x = frame.origin.x + (frame.size.width - width) * 0.5
            y = max(frame.origin.y + 88.0, visible.origin.y + 24.0)
        else:
            x, y = 400.0, 90.0

        rect = Foundation.NSMakeRect(round(x), round(y), round(width), round(height))
        self._panel.setFrame_display_(rect, True)
        self._fx.setFrame_(Foundation.NSMakeRect(0.0, 0.0, round(width), round(height)))
        self._tint_view.setFrame_(Foundation.NSMakeRect(0.0, 0.0, round(width), round(height)))
        if self._fx.layer() is not None:
            self._fx.layer().setCornerRadius_(min(22.0, height * 0.38))
        self._panel.orderFrontRegardless()

    def _apply_status_bar_state(self, status: str) -> None:
        self._status = status
        if self._status_item is None:
            return
        btn = self._status_item.button()
        if btn is None:
            return
        img, fallback_text = self._icons.get(status, self._icons["ready"])
        if img is not None:
            btn.setImage_(img)
            if status == "loading":
                btn.setTitle_(" 加载中")
            elif status == "needs_permission":
                btn.setTitle_(" 待授权")
            else:
                btn.setTitle_("")
        else:
            btn.setImage_(None)
            btn.setTitle_(fallback_text)

        tooltip_map = {
            "loading": "xsser输入法 · 模型加载中",
            "needs_permission": "xsser输入法 · 等待系统权限授权",
            "ready": "xsser输入法 · 就绪",
            "recording": "xsser输入法 · 正在录音",
            "checking": "xsser输入法 · 全文自检中",
            "transcribing": "xsser输入法 · 语音识别中",
        }
        btn.setToolTip_(tooltip_map.get(status, "xsser输入法"))

    def _populate_menu(self, menu) -> None:
        menu.removeAllItems()
        state = self._get_state() or {}
        status = str(state.get("status", self._status))
        trigger_mode = str(state.get("trigger_mode", "hold"))
        delivery_mode = str(state.get("delivery_mode", "smart_two_phase"))
        language = state.get("language")
        llm_on = bool(state.get("post_process_enabled", True))
        screen_ctx_on = bool(state.get("screen_context_discovery_enabled", True))
        vocab_count = int(state.get("vocab_count", 0))
        backend_label = str(state.get("backend_label", "MLX"))
        history = list(state.get("history", []))[:5]

        status_label_map = {
            "loading": "加载中",
            "needs_permission": "待授权",
            "ready": "就绪",
            "recording": "录音中",
            "stopping": "整理音频",
            "checking": "自检中",
            "transcribing": "识别中",
        }
        st_cn = status_label_map.get(status, "就绪")
        if status == "needs_permission":
            header_title = "待授权 · 请打开设置中心完成权限配置"
        elif status == "loading":
            header_title = f"加载中 · {backend_label} 离线引擎"
        else:
            header_title = f"{st_cn} · {backend_label} · {vocab_count} 热词"

        def _set_menu_icon(mi, sym_name: str | None) -> None:
            if not sym_name:
                return
            img = make_symbol_image(sym_name, point_size=13.0, template=True)
            if img is not None:
                mi.setImage_(img)

        def _add_disabled(title: str, symbol: str | None = None) -> None:
            mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                title, None, ""
            )
            mi.setEnabled_(False)
            _set_menu_icon(mi, symbol)
            menu.addItem_(mi)

        def _add_action(
            target_menu,
            title: str,
            selector: str,
            *,
            checked: bool = False,
            represented: Any = None,
            symbol: str | None = None,
        ) -> None:
            mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                title, selector, ""
            )
            mi.setTarget_(self._bridge)
            mi.setEnabled_(True)
            mi.setState_(
                AppKit.NSControlStateValueOn if checked else AppKit.NSControlStateValueOff
            )
            if represented is not None:
                mi.setRepresentedObject_(represented)
            _set_menu_icon(mi, symbol)
            target_menu.addItem_(mi)

        _add_disabled(header_title, symbol="waveform")
        menu.addItem_(AppKit.NSMenuItem.separatorItem())

        _add_action(
            menu,
            "打开设置与词库中心...",
            "onOpenSettings:",
            symbol="slider.horizontal.3",
        )
        menu.addItem_(AppKit.NSMenuItem.separatorItem())

        # 识别语种二级子菜单
        lang_parent = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            f"识别语种：{language_menu_label(language)}", None, ""
        )
        lang_parent.setEnabled_(True)
        _set_menu_icon(lang_parent, "globe")
        lang_sub = AppKit.NSMenu.alloc().init()
        lang_sub.setAutoenablesItems_(False)
        cur_lang_norm = (str(language).strip().lower() if language else None)
        for code, title_cn, _badge in LANGUAGE_OPTIONS:
            _add_action(
                lang_sub,
                title_cn,
                "onSelectLanguage:",
                checked=(cur_lang_norm == code),
                represented=("__auto__" if code is None else code),
            )
        lang_parent.setSubmenu_(lang_sub)
        menu.addItem_(lang_parent)

        # 触发模式二级子菜单
        trig_cn = "按一下开始，再按停止" if trigger_mode == "toggle" else "按住说话，松开结束"
        trig_parent = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            f"触发方式：{trig_cn}", None, ""
        )
        trig_parent.setEnabled_(True)
        _set_menu_icon(trig_parent, "keyboard")
        trig_sub = AppKit.NSMenu.alloc().init()
        trig_sub.setAutoenablesItems_(False)
        _add_action(trig_sub, "按住说话，松开即结束识别", "onSelectHold:", checked=(trigger_mode != "toggle"))
        _add_action(trig_sub, "按一下开始录音，再按一下停止", "onSelectToggle:", checked=(trigger_mode == "toggle"))
        trig_parent.setSubmenu_(trig_sub)
        menu.addItem_(trig_parent)

        # 上屏策略二级子菜单
        deliv_cn = "自动识别后上屏" if delivery_mode == "after_check" else "智能双段式"
        deliv_parent = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            f"上屏策略：{deliv_cn}", None, ""
        )
        deliv_parent.setEnabled_(True)
        _set_menu_icon(deliv_parent, "arrow.turn.down.left")
        deliv_sub = AppKit.NSMenu.alloc().init()
        deliv_sub.setAutoenablesItems_(False)
        _add_action(
            deliv_sub,
            "自动 AI 识别完成后一次上屏（推荐）",
            "onSelectDeliveryMode:",
            checked=(delivery_mode == "after_check"),
            represented="after_check",
        )
        _add_action(
            deliv_sub,
            "智能双段式（仅原生文本框原地替换）",
            "onSelectDeliveryMode:",
            checked=(delivery_mode != "after_check"),
            represented="smart_two_phase",
        )
        deliv_parent.setSubmenu_(deliv_sub)
        menu.addItem_(deliv_parent)

        menu.addItem_(AppKit.NSMenuItem.separatorItem())

        _add_action(
            menu,
            "全文纠错",
            "onToggleLLM:",
            checked=llm_on,
            symbol="wand.and.stars",
        )
        _add_action(
            menu,
            "屏幕上下文自动识词",
            "onToggleScreenContext:",
            checked=screen_ctx_on,
            symbol="text.viewfinder",
        )

        menu.addItem_(AppKit.NSMenuItem.separatorItem())

        if history:
            _add_disabled("最近识别记录", symbol="clock")
            for item in history:
                full_text = str(item.get("text", "")).strip()
                if not full_text:
                    continue
                single_line = " ".join(full_text.splitlines()).strip()
                corrected_flag = bool(item.get("corrected", False))
                if not corrected_flag:
                    raw_cmp = str(item.get("draft") or item.get("raw") or "").strip()
                    if raw_cmp and raw_cmp != full_text:
                        corrected_flag = True
                max_len = 28 if corrected_flag else 34
                preview = single_line if len(single_line) <= max_len else single_line[: max_len - 1] + "…"
                ts_str = str(item.get("time", ""))
                short_t = ts_str[-8:-3] if len(ts_str) >= 8 else ""
                tag = "[已更正] " if corrected_flag else ""
                label = f"{short_t}  {tag}{preview}" if short_t else f"{tag}{preview}"
                _add_action(menu, label, "onCopyHistory:", represented=full_text)
        else:
            _add_disabled("最近识别记录 · 暂无", symbol="clock")

        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        _add_action(menu, "查看运行日志", "onOpenLog:", symbol="doc.text")
        _add_action(menu, "重启语音服务", "onRestartService:", symbol="arrow.clockwise")
        _add_action(menu, "退出", "onQuitService:", symbol="power")

    def _measure_primary(
        self,
        text: str,
        max_width: float,
        max_lines: int,
        font_size: float = 14.5,
        weight: Any = None,
    ) -> tuple[float, float]:
        wgt = weight if weight is not None else AppKit.NSFontWeightMedium
        self._primary.setFont_(AppKit.NSFont.systemFontOfSize_weight_(font_size, wgt))
        self._primary.setMaximumNumberOfLines_(max_lines)
        self._primary.setUsesSingleLineMode_(max_lines == 1)
        if self._primary.cell() is not None:
            self._primary.cell().setWraps_(max_lines > 1)
            self._primary.cell().setTruncatesLastVisibleLine_(True)
        self._primary.setStringValue_(text)
        max_h = max_lines * (font_size + 7.5) + 4.0
        size = self._primary.sizeThatFits_(Foundation.NSMakeSize(max_width, max_h))
        w = min(max_width, math.ceil(float(size.width)) + 4.0)
        h = max(21.0, min(max_h, math.ceil(float(size.height)) + 2.0))
        return w, h

    def _layout_recording_capsule_main(self) -> None:
        """布局豆包风录音实时流式文字胶囊：顶栏（红点+10柱声波+秒表+语种徽标）+ 下方 1~3 行实时文字。"""
        partial = self._rec_partial_text.strip()
        lang_label = self._rec_lang_label or "中英混输"

        pill_w = self._pill.configureText_bg_border_fg_(
            lang_label,
            _rgba(1.0, 1.0, 1.0, 0.13),
            _rgba(1.0, 1.0, 1.0, 0.18),
            _rgba(0.90, 0.94, 1.0, 0.92),
        )

        top_bar_h = 24.0
        top_pad = 12.0
        bottom_pad = 13.0
        gap_y = 8.0
        side_pad = 16.0

        if not partial:
            display_text = "正在聆听..."
            self._primary.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.56))
            width = 372.0
            max_text_w = width - side_pad * 2
            _tw, th = self._measure_primary(display_text, max_text_w, max_lines=1, font_size=14.0)
        else:
            display_text = _tail_clip_for_live_display(partial, max_chars=92)
            self._primary.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.97))
            # 先按最大宽度估算，文本短时保持紧凑 392px，长句平滑扩宽到 500px
            probe_w, _probe_h = self._measure_primary(
                display_text, 500.0 - side_pad * 2, max_lines=3, font_size=14.5
            )
            width = max(392.0, min(500.0, probe_w + side_pad * 2 + 6.0))
            max_text_w = width - side_pad * 2
            _tw, th = self._measure_primary(display_text, max_text_w, max_lines=3, font_size=14.5)

        height = top_pad + top_bar_h + gap_y + th + bottom_pad
        top_y = height - top_pad - top_bar_h

        self._badge.setFrame_(Foundation.NSMakeRect(side_pad, top_y + 2.0, 20.0, 20.0))
        self._meter.setFrame_(Foundation.NSMakeRect(side_pad + 26.0, top_y + 2.0, 62.0, 20.0))
        self._stopwatch.setFrame_(Foundation.NSMakeRect(side_pad + 96.0, top_y + 2.0, 52.0, 19.0))
        self._pill.setFrame_(
            Foundation.NSMakeRect(width - side_pad - pill_w, top_y + 2.0, pill_w, 20.0)
        )
        self._primary.setFrame_(
            Foundation.NSMakeRect(side_pad, bottom_pad, width - side_pad * 2, th)
        )

        self._badge.setHidden_(False)
        self._meter.setHidden_(False)
        self._stopwatch.setHidden_(False)
        self._pill.setHidden_(False)
        self._primary.setHidden_(False)
        self._meta.setHidden_(True)

        self._position_and_show_panel(width, height)

    def _show_recording_main(
        self,
        trigger_mode: str,
        hotkey_keycode: int,
        lang_label: str = "中英混输",
    ) -> None:
        self._cancel_hide_timer()
        self._apply_status_bar_state("recording")
        if not self._hud_enabled:
            return
        self._hud_state = "recording"
        self._latest_rms = 0.0
        self._rec_start_mono = time.monotonic()
        self._rec_elapsed_override = None
        self._rec_lang_label = lang_label or "中英混输"
        self._rec_partial_text = ""
        self._meter.resetLevels()
        self._badge.setMode_("recording")
        self._stopwatch.setStringValue_("00:00")
        self._layout_recording_capsule_main()
        self._start_anim_timer()

    def _update_live_transcript_main(
        self,
        partial_text: str,
        elapsed: float,
        lang_label: str = "中英混输",
    ) -> None:
        if not self._hud_enabled:
            return
        if self._hud_state != "recording":
            self._hud_state = "recording"
            self._badge.setMode_("recording")
            self._apply_status_bar_state("recording")
            self._start_anim_timer()
        self._rec_partial_text = (partial_text or "").strip()
        if lang_label:
            self._rec_lang_label = lang_label
        if elapsed is not None and elapsed >= 0.0:
            self._rec_elapsed_override = float(elapsed)
            self._stopwatch.setStringValue_(_format_stopwatch(elapsed))
        self._layout_recording_capsule_main()

    def _show_checking_main(self, draft_text: str) -> None:
        self._cancel_hide_timer()
        self._apply_status_bar_state("checking")
        if not self._hud_enabled:
            return
        self._hud_state = "checking"
        self._badge.setMode_("checking")

        clean_draft = _tail_clip_for_live_display(draft_text, max_chars=96) or "正在整理识别结果..."
        pill_w = self._pill.configureText_bg_border_fg_(
            "自检中",
            _rgba(0.42, 0.39, 1.0, 0.30),
            _rgba(0.62, 0.60, 1.0, 0.45),
            _rgba(0.84, 0.84, 1.0, 0.98),
        )

        side_pad = 16.0
        left_x = side_pad + 28.0
        right_block_w = pill_w + side_pad + 12.0
        max_panel_w = 520.0
        max_text_w = max_panel_w - left_x - right_block_w

        self._primary.setTextColor_(_rgba(0.96, 0.97, 1.0, 0.95))
        tw, th = self._measure_primary(clean_draft, max_text_w, max_lines=3, font_size=14.0)

        width = max(320.0, min(max_panel_w, left_x + tw + right_block_w))
        height = max(56.0, th + 28.0)

        self._badge.setFrame_(Foundation.NSMakeRect(side_pad, (height - 20.0) * 0.5, 20.0, 20.0))
        self._primary.setFrame_(
            Foundation.NSMakeRect(left_x, (height - th) * 0.5 - 0.5, width - left_x - right_block_w, th)
        )
        self._pill.setFrame_(
            Foundation.NSMakeRect(width - side_pad - pill_w, (height - 22.0) * 0.5, pill_w, 22.0)
        )

        self._badge.setHidden_(False)
        self._primary.setHidden_(False)
        self._pill.setHidden_(False)
        self._meter.setHidden_(True)
        self._stopwatch.setHidden_(True)
        self._meta.setHidden_(True)

        self._position_and_show_panel(width, height)
        self._start_anim_timer()

    def _show_transcribing_main(self, post_process_enabled: bool) -> None:
        self._cancel_hide_timer()
        self._apply_status_bar_state("transcribing")
        if not self._hud_enabled:
            return
        self._hud_state = "transcribing"
        self._badge.setMode_("transcribing")

        label = "正在识别并自检..." if post_process_enabled else "语音识别中..."
        self._primary.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.96))
        tw, th = self._measure_primary(label, 280.0, max_lines=1, font_size=14.0)

        width = max(210.0, 48.0 + tw + 22.0)
        height = 54.0
        self._badge.setFrame_(Foundation.NSMakeRect(16.0, (height - 20.0) * 0.5, 20.0, 20.0))
        self._primary.setFrame_(Foundation.NSMakeRect(44.0, (height - th) * 0.5 - 0.5, tw, th))

        self._badge.setHidden_(False)
        self._primary.setHidden_(False)
        self._meter.setHidden_(True)
        self._stopwatch.setHidden_(True)
        self._pill.setHidden_(True)
        self._meta.setHidden_(True)

        self._position_and_show_panel(width, height)
        self._start_anim_timer()

    def _show_result_main(
        self,
        text: str,
        elapsed: float | None,
        corrected: bool,
        duration: float,
    ) -> None:
        self._stop_anim_timer()
        self._cancel_hide_timer()
        if not self._hud_enabled:
            return
        self._hud_state = "result"
        self._badge.setMode_("result")

        clean_text = _tail_clip_for_live_display(text, max_chars=100)
        meta_str = f"{elapsed:.1f}s" if elapsed is not None else ""
        meta_w = 38.0 if meta_str else 0.0

        pill_w = 0.0
        if corrected:
            pill_w = self._pill.configureText_bg_border_fg_(
                "已自动更正",
                _rgba(0.08, 0.72, 0.58, 0.30),
                _rgba(0.20, 0.90, 0.72, 0.52),
                _rgba(0.68, 1.0, 0.90, 0.98),
            )

        side_pad = 16.0
        left_x = side_pad + 28.0
        right_parts = 0.0
        if pill_w > 0:
            right_parts += pill_w
        if meta_w > 0:
            right_parts += (8.0 if right_parts > 0 else 0.0) + meta_w
        right_block_w = side_pad + (right_parts + 12.0 if right_parts > 0 else 4.0)

        max_panel_w = 540.0
        max_text_w = max(180.0, max_panel_w - left_x - right_block_w)

        self._primary.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.97))
        tw, th = self._measure_primary(clean_text, max_text_w, max_lines=3, font_size=14.0)

        width = max(250.0, min(max_panel_w, left_x + tw + right_block_w))
        height = max(56.0, th + 28.0)

        self._badge.setFrame_(Foundation.NSMakeRect(side_pad, (height - 20.0) * 0.5, 20.0, 20.0))
        self._primary.setFrame_(
            Foundation.NSMakeRect(left_x, (height - th) * 0.5 - 0.5, width - left_x - right_block_w, th)
        )

        cursor_right = width - side_pad
        if meta_str:
            self._meta.setStringValue_(meta_str)
            self._meta.setFrame_(
                Foundation.NSMakeRect(cursor_right - meta_w, (height - 17.0) * 0.5, meta_w, 17.0)
            )
            self._meta.setHidden_(False)
            cursor_right -= meta_w + 8.0
        else:
            self._meta.setHidden_(True)

        if corrected and pill_w > 0:
            self._pill.setFrame_(
                Foundation.NSMakeRect(cursor_right - pill_w, (height - 22.0) * 0.5, pill_w, 22.0)
            )
            self._pill.setHidden_(False)
        else:
            self._pill.setHidden_(True)

        self._badge.setHidden_(False)
        self._primary.setHidden_(False)
        self._meter.setHidden_(True)
        self._stopwatch.setHidden_(True)

        self._position_and_show_panel(width, height)
        self._schedule_auto_hide(max(0.5, duration))

    def _show_warning_main(self, message: str, duration: float) -> None:
        self._stop_anim_timer()
        self._cancel_hide_timer()
        if not self._hud_enabled:
            return
        self._hud_state = "warning"
        self._badge.setMode_("warning")

        clean_msg = " ".join((message or "").splitlines()).strip()
        self._primary.setTextColor_(_rgba(1.0, 0.94, 0.84, 0.98))
        max_text_w = 460.0 - 44.0 - 20.0
        tw, th = self._measure_primary(clean_msg, max_text_w, max_lines=2, font_size=13.5)

        height = max(54.0, th + 28.0)
        width = max(240.0, min(460.0, 44.0 + tw + 20.0))

        self._badge.setFrame_(Foundation.NSMakeRect(16.0, (height - 20.0) * 0.5, 20.0, 20.0))
        self._primary.setFrame_(Foundation.NSMakeRect(44.0, (height - th) * 0.5 - 0.5, tw, th))

        self._badge.setHidden_(False)
        self._primary.setHidden_(False)
        self._meter.setHidden_(True)
        self._stopwatch.setHidden_(True)
        self._pill.setHidden_(True)
        self._meta.setHidden_(True)

        self._position_and_show_panel(width, height)
        self._schedule_auto_hide(max(0.5, duration))

    def _show_loading_main(self, message: str, show_hud: bool) -> None:
        self._cancel_hide_timer()
        self._apply_status_bar_state("loading")
        if not show_hud or not self._hud_enabled:
            return
        self._hud_state = "loading"
        self._badge.setMode_("loading")

        self._primary.setTextColor_(_rgba(1.0, 1.0, 1.0, 0.94))
        tw, th = self._measure_primary(message, 320.0, max_lines=1, font_size=13.5)
        width = max(220.0, 44.0 + tw + 20.0)
        height = 54.0

        self._badge.setFrame_(Foundation.NSMakeRect(16.0, (height - 20.0) * 0.5, 20.0, 20.0))
        self._primary.setFrame_(Foundation.NSMakeRect(44.0, (height - th) * 0.5 - 0.5, tw, th))

        self._badge.setHidden_(False)
        self._primary.setHidden_(False)
        self._meter.setHidden_(True)
        self._stopwatch.setHidden_(True)
        self._pill.setHidden_(True)
        self._meta.setHidden_(True)

        self._position_and_show_panel(width, height)
        self._start_anim_timer()

    def _hide_hud_main(self) -> None:
        self._cancel_hide_timer()
        self._stop_anim_timer()
        self._hud_state = "idle"
        self._panel.orderOut_(None)

    def _cleanup_main(self) -> None:
        self._hide_hud_main()
        if self._tick_timer is not None:
            try:
                self._tick_timer.invalidate()
            except Exception:
                pass
            self._tick_timer = None
        if self._status_item is not None:
            try:
                AppKit.NSStatusBar.systemStatusBar().removeStatusItem_(self._status_item)
            except Exception:
                pass
            self._status_item = None

    # ---- 线程安全外部 API ----

    def update_audio_rms(self, rms: float) -> None:
        self._latest_rms = rms

    def set_hud_enabled(self, enabled: bool) -> None:
        self._hud_enabled = bool(enabled)
        if not self._hud_enabled:
            _on_main(self._hide_hud_main)

    def set_status(self, status: str) -> None:
        _on_main(self._apply_status_bar_state, status)

    def show_loading(self, message: str = "正在加载本地模型...", show_hud: bool = False) -> None:
        _on_main(self._show_loading_main, message, show_hud)

    def show_ready(self, hide_hud: bool = True) -> None:
        def _do() -> None:
            self._apply_status_bar_state("ready")
            if hide_hud:
                self._hide_hud_main()

        _on_main(_do)

    def show_recording(
        self,
        trigger_mode: str = "hold",
        hotkey_keycode: int = 61,
        lang_label: str = "中英混输",
    ) -> None:
        _on_main(self._show_recording_main, trigger_mode, hotkey_keycode, lang_label)

    def update_live_transcript(
        self,
        partial_text: str,
        elapsed: float,
        lang_label: str = "中英混输",
    ) -> None:
        _on_main(self._update_live_transcript_main, partial_text, elapsed, lang_label)

    def show_checking(self, draft_text: str) -> None:
        _on_main(self._show_checking_main, draft_text)

    def show_transcribing(self, post_process_enabled: bool = True) -> None:
        _on_main(self._show_transcribing_main, post_process_enabled)

    def show_result(
        self,
        text: str,
        elapsed: float | None = None,
        corrected: bool = False,
        duration: float = 2.0,
    ) -> None:
        _on_main(self._show_result_main, text, elapsed, corrected, duration)

    def show_warning(self, message: str, duration: float = 2.5) -> None:
        _on_main(self._show_warning_main, message, duration)

    def hide_hud(self) -> None:
        _on_main(self._hide_hud_main)

    def panel_window_number(self) -> int:
        return int(self._panel.windowNumber())

    def is_panel_visible(self) -> bool:
        return bool(self._panel.isVisible())

    def _stop_app_main(self) -> None:
        self._cleanup_main()
        self._app.stop_(None)
        ev = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            AppKit.NSEventTypeApplicationDefined,
            Foundation.NSMakePoint(0.0, 0.0),
            0,
            0.0,
            0,
            None,
            0,
            0,
            0,
        )
        if ev is not None:
            self._app.postEvent_atStart_(ev, True)

    def stop(self) -> None:
        _on_main(self._stop_app_main)

    def terminate(self) -> None:
        self.stop()

    def run(self) -> None:
        self._app.run()


def _run_selftest() -> int:
    """独立真实 AppKit 验收：校验全状态渲染、CGWindow 可见性与前台焦点零抢占。"""
    ws = AppKit.NSWorkspace.sharedWorkspace()
    before_app = ws.frontmostApplication()
    before_pid = before_app.processIdentifier() if before_app else -1
    before_name = str(before_app.localizedName()) if before_app else "unknown"

    state = {
        "status": "ready",
        "trigger_mode": "hold",
        "delivery_mode": "smart_two_phase",
        "language": None,
        "post_process_enabled": True,
        "screen_context_discovery_enabled": True,
        "backend_label": "MLX",
        "vocab_count": 91,
        "history": [
            {
                "time": "2026-12-15 20:40:00",
                "draft": "帮我看一下迪米特的美西套餐",
                "text": "帮我看一下 DMIT 的美西套餐",
                "corrected": True,
            }
        ],
    }
    ui = VoiceInputUI(get_state=lambda: state, create_status_bar=True)
    checks: list[tuple[str, bool, str]] = []

    def _front_pid() -> tuple[int, str]:
        fa = ws.frontmostApplication()
        return (fa.processIdentifier() if fa else -1, str(fa.localizedName()) if fa else "unknown")

    def _window_present(win_num: int) -> bool:
        info = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
        )
        for w in info or []:
            if int(w.get("kCGWindowNumber", -1)) == win_num:
                return True
        return False

    def _run_step(step_name: str, fn: Callable[[], None], expect_visible: bool, wait_s: float) -> None:
        fn()
        end = time.time() + wait_s
        while time.time() < end:
            if step_name in ("recording", "streaming"):
                ui.update_audio_rms(0.05 + 0.04 * abs(math.sin(time.time() * 9.0)))
            Foundation.NSRunLoop.mainRunLoop().runUntilDate_(
                Foundation.NSDate.dateWithTimeIntervalSinceNow_(0.04)
            )
        cur_pid, cur_name = _front_pid()
        vis = ui.is_panel_visible()
        win_on_screen = _window_present(ui.panel_window_number()) if expect_visible else True
        no_steal = (cur_pid == before_pid) and (not ui._panel.isKeyWindow()) and (not ui._app.isActive())
        ok = no_steal and (vis == expect_visible) and win_on_screen
        checks.append(
            (
                step_name,
                ok,
                f"front={cur_name}({cur_pid})=={before_name}({before_pid}) "
                f"visible={vis} cgwin={win_on_screen} key={ui._panel.isKeyWindow()} active={ui._app.isActive()}",
            )
        )

    try:
        _run_step("recording", lambda: ui.show_recording("hold", 61, "中英混输"), True, 0.35)
        _run_step(
            "streaming",
            lambda: ui.update_live_transcript(
                "帮我看一下 DMIT 的美西 CN2 线路延迟，顺便把安装包打包好",
                6.0,
                "中英混输",
            ),
            True,
            0.35,
        )
        _run_step(
            "checking",
            lambda: ui.show_checking("帮我看一下迪米特的美西套餐，就是那个任意模芯片的安装包"),
            True,
            0.3,
        )
        _run_step(
            "result_corrected",
            lambda: ui.show_result("帮我看一下 DMIT 的美西套餐，以及任意芯片的安装包", 0.6, corrected=True, duration=1.5),
            True,
            0.3,
        )
        _run_step("hide", lambda: ui.show_ready(hide_hud=True), False, 0.15)
    finally:
        ui._cleanup_main()

    all_ok = True
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}: {detail}", flush=True)
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(_run_selftest())
