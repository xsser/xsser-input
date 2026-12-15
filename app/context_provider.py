#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三源零隐私泄露本地上下文感知器（耗时 < 8ms，纯离线内存/macOS 原生 API）：
1. 跨句对话记忆：通过 runtime_paths.get_history_path() 提取最近 4 分钟内的前 3 句语音转写；
2. 深度前台应用与可见屏幕感知（NSWorkspace + ApplicationServices AXUIElement）：
   - 读取前台 App 名称、Bundle ID、窗口标题与焦点输入框 AXValue（最高 2000 字，严禁读取 Secure 密码框）；
   - 限时 < 8ms 广度优先扫描当前活跃窗口可见 AXStaticText / AXDescription 子节点（严格跳过 Secure 密码框子树）；
   - 动态挖掘词表外的生僻英文专有名词、大写缩写（2~10 字母如 DMIT）、首字母大写专有词（Dmit / Cloudcone）、
     驼峰词（ByteVirt / SherpaOnnx / OpenClaw）与技术域名实体，输出到 `dynamic_oov_terms`；
3. 动态 Top-K 热词路由器：将静态词表与屏幕动态实体融合为高信噪比热词集，供 Stage 1 前缀树偏置与 Stage 2 实体校正。
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

try:
    from runtime_paths import get_history_path
except ImportError:
    from app.runtime_paths import get_history_path

try:
    import AppKit

    _HAS_APPKIT = True
except Exception:
    _HAS_APPKIT = False

try:
    import ApplicationServices as AX

    _HAS_AX = True
except Exception:
    _HAS_AX = False


# 极易在中英混读中被贪心首子词误听的核心高频前沿词（常驻高优保底）
_CORE_FRAGILE_TERMS: tuple[str, ...] = (
    "Pentest",
    "CyberStrike",
    "Cobalt Strike",
    "Burp Suite",
    "CodeQL",
    "Nuclei",
    "Webshell",
    "Shellcode",
    "Metasploit",
    "Mimikatz",
    "Payload",
    "Exploit",
    "PoC",
    "0-day",
    "CVE",
    "SSRF",
    "RCE",
    "SQLi",
    "XSS",
    "WAF",
    "EDR",
    "Claude",
    "Claude Code",
    "Gemini",
    "Subagent",
    "Antigravity",
    "AGY",
    "Codex",
    "Opus",
    "Sonnet",
    "Carbon",
    "Neon",
    "Argon",
    "Hydrogen",
    "Grok",
    "Qwen",
    "DeepSeek",
    "Harness",
    "Swarm",
    "MCP",
    "SKILL.md",
    "Clash",
    "Clash Verge",
    "WebRTC",
    "OpenSSH",
    "Tailscale",
    "LoRA",
    "vLLM",
    "MLX",
    "RLHF",
    "GRPO",
)

_DEV_APP_KEYWORDS = (
    "ghostty",
    "iterm",
    "terminal",
    "code",
    "cursor",
    "antigravity",
    "rex",
    "zed",
    "xcode",
    "pycharm",
    "idea",
    "warp",
    "tmux",
)

_NET_APP_KEYWORDS = (
    "clash",
    "shadowrocket",
    "wireshark",
    "surge",
    "tailscale",
    "chrome",
    "safari",
    "arc",
    "firefox",
)

# 2~3 字母常见大写停用词（避免把普通英文介词/UI 缩写误当专有实体）
_ALLCAPS_STOPWORDS = frozenset(
    {
        "IN", "ON", "TO", "OF", "IS", "AT", "BY", "OR", "IF", "AN", "AS", "IT",
        "NO", "OK", "UP", "WE", "ME", "MY", "SO", "DO", "AM", "PM", "BE", "HE",
        "THE", "AND", "FOR", "NOT", "BUT", "YOU", "ARE", "ALL", "NEW", "OLD",
        "OFF", "END", "ESC", "TAB", "DEL", "CMD", "ALT", "OPT", "ERR", "LOG",
    }
)

# 常见英文句首虚词、普通高频词与 macOS 界面通用标签（不当作生僻专有实体）
_COMMON_TITLE_STOPWORDS = frozenset(
    {
        "the", "this", "that", "these", "those", "with", "from", "have", "what",
        "when", "where", "which", "your", "their", "there", "here", "about",
        "after", "before", "could", "would", "should", "please", "thank", "thanks",
        "hello", "welcome", "settings", "preferences", "window", "search", "cancel",
        "close", "delete", "remove", "update", "submit", "select", "button", "menu",
        "file", "edit", "view", "help", "open", "save", "copy", "paste", "undo",
        "redo", "find", "back", "next", "done", "more", "show", "hide", "true",
        "false", "none", "null", "error", "warning", "info", "debug", "loading",
        "untitled", "default", "general", "system", "network", "status", "history",
        "account", "profile", "home", "page", "list", "item", "items", "name",
        "title", "value", "type", "mode", "size", "date", "time", "today",
        "yesterday", "tomorrow", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "january", "february", "march", "april",
        "june", "july", "august", "september", "october", "november", "december",
        "continue", "confirm", "apply", "reset", "clear", "refresh", "reload",
        "start", "stop", "pause", "resume", "send", "reply", "share", "export",
        "import", "download", "upload", "install", "uninstall", "enable", "disable",
        "check", "checking", "ready", "active", "inactive", "unknown", "other",
        "version", "build", "release", "notes", "details", "summary", "report",
        "chrome", "safari", "finder", "firefox", "messages", "mail", "preview",
        "activity", "monitor", "console", "terminal", "apple", "macbook",
        "http", "https", "localhost", "www", "com", "org", "net",
    }
)

_GENERIC_DOMAINS = frozenset(
    {
        "google.com", "apple.com", "example.com", "localhost.local",
        "mozilla.org", "w3.org", "wikipedia.org",
    }
)

# 兼容中英无空格混排（如 "正在对比DMIT与搬瓦工"）：禁止使用 \b（中文字符在 Python re 中属于 \w）
_ENTITY_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9]{1,23})(?![A-Za-z0-9_])")
_HYPHEN_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])([A-Z][A-Za-z0-9]{1,15}(?:-[A-Za-z0-9]{2,15})+)(?![A-Za-z0-9_\-])"
)
_DOMAIN_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_\-.])([A-Za-z][A-Za-z0-9\-]{1,22}\."
    r"(?:io|ai|dev|com|net|org|cloud|app|me|co|cn|hk|jp|gg|sh|xyz|tech|gguf|onnx))"
    r"(?!\.[A-Za-z0-9]|[A-Za-z0-9_\-])"
)
_HEX_LIKE_RE = re.compile(r"^[0-9a-fA-F]{8,}$")
_VERSION_LIKE_RE = re.compile(r"^[vV]\d+(?:\.\d+)*$")

# 缓存最近一次 capture_frontmost_ui_context 扫到的活跃窗口可见文本（保持 4-tuple 返回值完全兼容）
_WINDOW_SCAN_LOCK = threading.Lock()
_LAST_WINDOW_SCAN: tuple[tuple[str, str, str], float, str] | None = None
_WINDOW_SCAN_TTL_SECS = 90.0


@dataclass
class LiveContextSnapshot:
    """单次录音时刻捕获的本地上下文快照。"""

    app_name: str = ""
    bundle_id: str = ""
    window_title: str = ""
    focused_snippet: str = ""
    visible_window_text: str = ""
    recent_utterances: list[str] = field(default_factory=list)
    screen_and_history_terms: list[str] = field(default_factory=list)
    dynamic_oov_terms: list[str] = field(default_factory=list)
    stage1_hotwords: list[str] = field(default_factory=list)
    boosted_terms: set[str] = field(default_factory=set)


def _safe_ax_attr(element, attr_name: str):
    if not _HAS_AX or element is None:
        return None
    try:
        err, val = AX.AXUIElementCopyAttributeValue(element, attr_name, None)
        if err == 0 and val is not None:
            return val
    except Exception:
        pass
    return None


def _is_secure_ax_element(element) -> bool:
    """严格判定 AX 节点是否属于密码输入框（AXSecureTextField / Secure 子角色），绝不读取其内容。"""
    role = str(_safe_ax_attr(element, "AXRole") or "")
    if "Secure" in role:
        return True
    subrole = str(_safe_ax_attr(element, "AXSubrole") or "")
    if "Secure" in subrole:
        return True
    return False


def scan_window_visible_texts(
    win_el,
    *,
    max_ms: float = 7.5,
    max_nodes: int = 120,
    max_chars: int = 3600,
) -> str:
    """
    限时 < 8ms 广度优先遍历当前活跃窗口可见 AXStaticText / AXDescription 子节点。
    严格跳过任意 Secure 密码框及其子树，不阻塞主线程、不抢焦点。
    """
    if not _HAS_AX or win_el is None:
        return ""

    deadline = time.perf_counter() + max(0.5, float(max_ms)) / 1000.0
    queue: deque = deque([win_el])
    visited = 0
    total_chars = 0
    chunks: list[str] = []
    seen_chunks: set[str] = set()

    def _add_chunk(raw_val) -> None:
        nonlocal total_chars
        if not isinstance(raw_val, str):
            return
        txt = " ".join(raw_val.split()).strip()
        if not txt or len(txt) < 2 or txt in seen_chunks:
            return
        if len(txt) > 320:
            txt = txt[:320]
        seen_chunks.add(txt)
        chunks.append(txt)
        total_chars += len(txt) + 1

    while queue and visited < max_nodes and total_chars < max_chars:
        if time.perf_counter() >= deadline:
            break
        el = queue.popleft()
        visited += 1

        try:
            role = str(_safe_ax_attr(el, "AXRole") or "")
            if "Secure" in role:
                continue
            subrole = str(_safe_ax_attr(el, "AXSubrole") or "")
            if "Secure" in subrole:
                continue

            if role in ("AXStaticText", "AXHeading", "AXLink", "AXCell", "AXTextArea", "AXTextField"):
                _add_chunk(_safe_ax_attr(el, "AXValue"))
                _add_chunk(_safe_ax_attr(el, "AXTitle"))
                _add_chunk(_safe_ax_attr(el, "AXDescription"))
            else:
                desc = _safe_ax_attr(el, "AXDescription")
                if isinstance(desc, str) and 2 <= len(desc.strip()) <= 200:
                    _add_chunk(desc)
                if role in ("AXTabGroup", "AXRadioButton", "AXWebArea", "AXGroup"):
                    t = _safe_ax_attr(el, "AXTitle")
                    if isinstance(t, str) and 2 <= len(t.strip()) <= 160:
                        _add_chunk(t)

            if total_chars >= max_chars or time.perf_counter() >= deadline:
                break

            children = _safe_ax_attr(el, "AXVisibleChildren")
            if not children:
                children = _safe_ax_attr(el, "AXChildren")
            if children:
                # 每层最多入队前 24 个可见子节点，防止巨型列表耗尽 8ms 预算
                count_added = 0
                for child in children:
                    if child is None:
                        continue
                    queue.append(child)
                    count_added += 1
                    if count_added >= 24 or len(queue) >= max_nodes:
                        break
        except Exception:
            continue

    return " \n ".join(chunks)[:max_chars]


def capture_frontmost_ui_context(
    max_snippet_chars: int = 2000,
    *,
    max_window_scan_ms: float = 7.5,
) -> tuple[str, str, str, str]:
    """
    无锁毫秒级读取当前前台 App、窗口标题、焦点输入框文本（最高 2000 字）及可见窗口文本树（< 8ms BFS）。
    返回标准 4 元组 `(app_name, bundle_id, win_title, focused_snippet)` 保持全链路兼容，
    同时将可见窗口文本写入短期内存快照供 `build_live_context` 提取 `dynamic_oov_terms`。
    """
    global _LAST_WINDOW_SCAN

    app_name = ""
    bundle_id = ""
    win_title = ""
    snippet = ""
    visible_text = ""

    if not _HAS_APPKIT:
        return app_name, bundle_id, win_title, snippet

    pid = 0
    try:
        ws = AppKit.NSWorkspace.sharedWorkspace()
        app = ws.frontmostApplication()
        if app is not None:
            app_name = str(app.localizedName() or "").strip()
            bundle_id = str(app.bundleIdentifier() or "").strip()
            pid = int(app.processIdentifier() or 0)
    except Exception:
        pass

    if not _HAS_AX or pid <= 0:
        return app_name, bundle_id, win_title, snippet

    try:
        if not AX.AXIsProcessTrusted():
            return app_name, bundle_id, win_title, snippet

        app_el = AX.AXUIElementCreateApplication(pid)
        win_el = _safe_ax_attr(app_el, "AXFocusedWindow")
        if win_el is not None:
            t = _safe_ax_attr(win_el, "AXTitle")
            if isinstance(t, str):
                win_title = t.strip()[:200]

        foc_el = _safe_ax_attr(app_el, "AXFocusedUIElement")
        if foc_el is not None and not _is_secure_ax_element(foc_el):
            val = _safe_ax_attr(foc_el, "AXValue")
            if isinstance(val, str) and val.strip():
                raw_val = val.strip()
                if len(raw_val) <= max_snippet_chars:
                    snippet = raw_val
                else:
                    # 默认取末尾（光标通常在正在输入段落的末尾）
                    snippet = raw_val[-max_snippet_chars:]

        if win_el is not None:
            visible_text = scan_window_visible_texts(
                win_el,
                max_ms=max_window_scan_ms,
            )
    except Exception:
        pass

    with _WINDOW_SCAN_LOCK:
        _LAST_WINDOW_SCAN = ((app_name, bundle_id, win_title), time.monotonic(), visible_text)

    return app_name, bundle_id, win_title, snippet


def _lookup_cached_window_scan(app_name: str, bundle_id: str, win_title: str) -> str:
    with _WINDOW_SCAN_LOCK:
        entry = _LAST_WINDOW_SCAN
    if entry is None:
        return ""
    key, ts, text = entry
    if key == (app_name, bundle_id, win_title) and (time.monotonic() - ts) <= _WINDOW_SCAN_TTL_SECS:
        return text
    return ""


def read_recent_utterances(
    history_path: Path | None = None,
    *,
    max_age_secs: float = 240.0,
    max_items: int = 3,
) -> list[str]:
    """读取最近 4 分钟内的前几句已转写文本，提供跨句对话连续性。"""
    resolved_path = Path(history_path) if history_path is not None else get_history_path()
    if not resolved_path.exists():
        return []
    now = time.time()
    recent: list[str] = []
    try:
        lines = resolved_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines[-15:]):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            ts = float(obj.get("ts") or 0.0)
            txt = str(obj.get("text") or "").strip()
            if not txt:
                continue
            if ts > 0 and (now - ts) > max_age_secs:
                continue
            recent.append(txt)
            if len(recent) >= max_items:
                break
    except Exception:
        return []
    recent.reverse()
    return recent


def _is_valid_oov_entity_token(cand: str) -> bool:
    """判定一个英文/数字 token 是否属于词表外专有名词、大写缩写或驼峰词。"""
    if not cand or cand.isdigit():
        return False
    if _VERSION_LIKE_RE.match(cand):
        return False
    if _HEX_LIKE_RE.match(cand) and any(ch.isdigit() for ch in cand):
        return False

    low = cand.lower()
    if low in _COMMON_TITLE_STOPWORDS:
        return False

    # 1. 全大写缩写：2~10 字母（或字母+数字，如 DMIT, CN2, CMIN2, S3, BGP, VPS）
    if cand.isupper() and 2 <= len(cand) <= 10:
        if cand in _ALLCAPS_STOPWORDS:
            return False
        letter_cnt = sum(1 for c in cand if c.isalpha())
        if letter_cnt >= 2 or (letter_cnt == 1 and any(c.isdigit() for c in cand)):
            return True
        return False

    # 2. 驼峰词 / 内部含大写字母（如 ByteVirt, SherpaOnnx, OpenClaw, macOS, iPhone）
    if len(cand) >= 3 and any(c.isupper() for c in cand[1:]) and any(c.islower() for c in cand):
        return True

    # 3. 首字母大写专有名词（如 Dmit, Cloudcone, Bandwagon, Racknerd）
    if cand[0].isupper() and any(c.islower() for c in cand[1:]):
        if len(cand) >= 4:
            return True
        # 3 字母首字母大写仅当非常见普通 3 字母词时放行
        if len(cand) == 3 and cand.upper() not in _ALLCAPS_STOPWORDS:
            return True

    return False


def extract_dynamic_oov_terms(
    prioritized_sources: list[str],
    vocab_terms: list[str],
    *,
    max_terms: int = 24,
) -> list[str]:
    """
    从按优先级排列的上下文文本片段中提取词表外动态专有词（保留规范大小写）。
    若同一词同时出现不同大小写形态（如 DMIT 与 Dmit），优先保留大写字母更多的规范形态；
    大写数相同时优先保留最近出现的形态。
    """
    vocab_low = {t.strip().lower() for t in vocab_terms if t and t.strip()}
    # key (lower) -> [best_form, upper_count, best_priority_idx, last_seq, first_seq]
    merged: dict[str, list] = {}
    seq = 0

    def _register(cand: str, prio: int) -> None:
        nonlocal seq
        cl = cand.lower()
        if not cl or cl in vocab_low:
            return
        u_cnt = sum(1 for c in cand if c.isupper())
        seq += 1
        cur = merged.get(cl)
        if cur is None:
            merged[cl] = [cand, u_cnt, prio, seq, seq]
        else:
            prev_u = cur[1]
            if u_cnt > prev_u:
                cur[0] = cand
                cur[1] = u_cnt
            elif u_cnt == prev_u:
                # 同一大写数量优先保留更近期出现的形态
                cur[0] = cand
            if prio < cur[2]:
                cur[2] = prio
            cur[3] = seq

    for prio, src in enumerate(prioritized_sources):
        if not src:
            continue

        # A. 技术域名实体（如 dmit.io, clawhub.ai, bandwagonhost.com）
        for m in _DOMAIN_ENTITY_RE.finditer(src):
            dom = m.group(1)
            dl = dom.lower()
            if dl in _GENERIC_DOMAINS or dl in vocab_low:
                continue
            _register(dom, prio)

        # B. 连字符复合专有词（如 Sherpa-ONNX, Qwen3-ASR）
        for m in _HYPHEN_ENTITY_RE.finditer(src):
            hy = m.group(1)
            if not _VERSION_LIKE_RE.match(hy):
                _register(hy, prio)

        # C. 全大写缩写 / 驼峰词 / 首字母大写专有名词
        for m in _ENTITY_TOKEN_RE.finditer(src):
            cand = m.group(1)
            if _is_valid_oov_entity_token(cand):
                _register(cand, prio)

    ranked = sorted(
        merged.values(),
        key=lambda item: (item[2], -item[1], item[4]),
    )
    return [item[0] for item in ranked[:max_terms]]


def build_live_context(
    vocab_terms: list[str],
    *,
    history_path: Path | None = None,
    max_stage1_hotwords: int = 34,
    precaptured_ui: tuple[str, ...] | None = None,
    enable_oov_discovery: bool = True,
) -> LiveContextSnapshot:
    """聚合最近历史 + 当前焦点窗口/输入框/可见屏幕上下文，并动态路由精炼热词与屏幕专有词。"""
    visible_window_text = ""
    if precaptured_ui is not None:
        if len(precaptured_ui) >= 5:
            app_name, bundle_id, win_title, snippet, visible_window_text = (
                str(precaptured_ui[0] or ""),
                str(precaptured_ui[1] or ""),
                str(precaptured_ui[2] or ""),
                str(precaptured_ui[3] or ""),
                str(precaptured_ui[4] or ""),
            )
        elif len(precaptured_ui) >= 4:
            app_name, bundle_id, win_title, snippet = (
                str(precaptured_ui[0] or ""),
                str(precaptured_ui[1] or ""),
                str(precaptured_ui[2] or ""),
                str(precaptured_ui[3] or ""),
            )
            visible_window_text = _lookup_cached_window_scan(app_name, bundle_id, win_title)
        else:
            padded = list(precaptured_ui) + [""] * (4 - len(precaptured_ui))
            app_name, bundle_id, win_title, snippet = [str(x or "") for x in padded[:4]]
    else:
        app_name, bundle_id, win_title, snippet = capture_frontmost_ui_context()
        visible_window_text = _lookup_cached_window_scan(app_name, bundle_id, win_title)

    # 焦点输入框截断上限 2000 字
    if len(snippet) > 2000:
        snippet = snippet[-2000:]

    recent = read_recent_utterances(history_path=history_path)

    context_blob = " \n ".join(
        [app_name, bundle_id, win_title, snippet, visible_window_text] + recent
    )
    context_low = context_blob.lower()

    boosted: set[str] = set()
    discovered_terms: list[str] = []
    seen_disc: set[str] = set()

    # 1. 从最近对话、窗口标题、焦点输入框与可见屏幕中精确提取已命中的词库术语
    for t in vocab_terms:
        tl = t.lower()
        hit = False
        if len(tl) <= 2:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", context_blob):
                hit = True
        else:
            if tl in context_low:
                hit = True
        if hit:
            boosted.add(t)
            if tl not in seen_disc:
                seen_disc.add(tl)
                discovered_terms.append(t)

    # 2. 深度挖掘词表外的屏幕/上下文生僻英文专有词、缩写、驼峰词与域名实体
    #    注意：严禁扫描 bundle_id，防止把 com.apple.Safari 拆成垃圾词
    dynamic_oov_terms: list[str] = []
    if enable_oov_discovery:
        prioritized_sources = [snippet, win_title] + list(reversed(recent)) + [visible_window_text]
        dynamic_oov_terms = extract_dynamic_oov_terms(
            prioritized_sources,
            vocab_terms,
            max_terms=24,
        )
        for oov in dynamic_oov_terms:
            boosted.add(oov)
            ol = oov.lower()
            if ol not in seen_disc:
                seen_disc.add(ol)
                discovered_terms.append(oov)

    # 3. 为 Stage 1 构造不超过 max_stage1_hotwords 的高信噪比动态热词表
    app_tag = f"{app_name} {bundle_id} {win_title}".lower()
    is_dev = any(k in app_tag for k in _DEV_APP_KEYWORDS)
    is_net = any(k in app_tag for k in _NET_APP_KEYWORDS)

    scored_vocab: list[tuple[float, int, str]] = []
    fragile_set = {w.lower() for w in _CORE_FRAGILE_TERMS}

    for idx, term in enumerate(vocab_terms):
        tl = term.lower()
        score = 0.0
        if term in boosted:
            score += 12.0
        if tl in fragile_set:
            score += 5.0
        if is_dev and tl in {
            "claude", "claude code", "gemini", "antigravity", "agy", "codex", "subagent",
            "harness", "mcp", "skill.md", "opus", "sonnet", "carbon", "neon",
            "git", "python", "typescript", "playwright", "mlx",
        }:
            score += 2.0
        if is_net and tl in {
            "clash", "clash verge", "mihomo", "tailscale", "webrtc", "vless",
            "vmess", "trojan", "wireguard", "sni", "tls", "socks5", "cloudflare",
        }:
            score += 2.5
        scored_vocab.append((score, -idx, term))

    stage1_list: list[str] = []
    seen_s1: set[str] = set()

    # 优先把当前屏幕实时捕获的动态 OOV 实体（最多 8 个）置入 Stage 1 热词前列
    for oov in dynamic_oov_terms[:8]:
        if len(stage1_list) >= max_stage1_hotwords:
            break
        ol = oov.lower()
        if ol not in seen_s1:
            seen_s1.add(ol)
            stage1_list.append(oov)

    scored_vocab.sort(reverse=True)
    for score, _, term in scored_vocab:
        if len(stage1_list) >= max_stage1_hotwords - 2:
            break
        if score <= 0.0:
            break
        if term.lower() not in seen_s1:
            seen_s1.add(term.lower())
            stage1_list.append(term)

    for dt in discovered_terms:
        if len(stage1_list) >= max_stage1_hotwords:
            break
        if dt.lower() not in seen_s1:
            seen_s1.add(dt.lower())
            stage1_list.append(dt)

    return LiveContextSnapshot(
        app_name=app_name,
        bundle_id=bundle_id,
        window_title=win_title,
        focused_snippet=snippet,
        visible_window_text=visible_window_text,
        recent_utterances=recent,
        screen_and_history_terms=discovered_terms[:24],
        dynamic_oov_terms=dynamic_oov_terms,
        stage1_hotwords=stage1_list,
        boosted_terms=boosted,
    )
