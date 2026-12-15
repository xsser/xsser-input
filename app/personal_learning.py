#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端侧无感个人语音与表达意图自学习引擎 (`personal_learning.py`)

核心能力：
1. 零打扰隐式反馈捕获（Post-Paste AX Diff + 快速重说检测）：
   - 粘贴完成后，音频仅在内存暂存 20 秒（默认绝不落盘）；
   - 通过焦点输入框锚点（前导/后随上下文）在 14 秒窗口内以 1.2 秒间隔非阻塞跟踪用户原地改字，
     在用户按下回车发送清空输入框前锁定最后一次有效修改快照；
   - 自动剥离用户在原句后正常继续打字追加的新句子，绝不误判为识别错误。
2. 三态编辑归因过滤器（`classify_user_edit`）：
   - `UNCHANGED`: 无实质修改（含用户在句尾继续追加其他新内容）-> 立即释放内存音频，零落盘；
   - `REJECT_REWRITE`: 音素相似度与核心词重合度双低（用户临时改主意删掉重写）-> 直接丢弃，防止污染训练集；
   - `PHONETIC_FIX`: 局部专有名词/中英混读/同音错字修正 -> 秒级写入动态热词/同音纠错表（<10ms 下一句即刻生效），
     并将该段音频以 0600 权限落盘同时送入 Stage 1 声学微调池与 Stage 2 意图微调池；
   - `INTENT_REFINEMENT`: 核心实词保留但删减了口语改口、废话或调整了句式语气 -> 仅送入 Stage 2 个人意图风格微调池，
     绝不混入 Stage 1 声学池（防止声学编码器学会吞字）。
3. SQLite 本地账本与 7:3 历史锚点重放池管理。
"""
from __future__ import annotations

import difflib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from phonetic_matcher import (
    _COMMON_ENGLISH_SKIP,
    consonant_skeleton,
    phonetic_similarity,
    text_to_unified_phones,
)

# 禁止被自动归因为"错词左侧"从而生成全局无条件替换规则（防止 Docker=>Dock、Gemini=>jev、thing=>sink 污染全局）
_PROTECTED_CANONICAL_LEFT_WORDS = frozenset(
    set(_COMMON_ENGLISH_SKIP)
    | {
        "docker", "dock", "doc", "claude", "gemini", "qwen", "deepseek", "codex",
        "antigravity", "subagent", "agent", "model", "thing", "think", "sink",
        "terminal", "python", "git", "github", "linux", "macos", "clash",
        "tailscale", "webrtc", "openssh", "openssl", "token", "prompt", "skill",
    }
)

try:
    import ApplicationServices as AX

    _HAS_AX = True
except Exception:
    _HAS_AX = False

_PUNCT_OR_SPACE_RE = re.compile(r"[\s，,。！？?!、；;：:\"'“”‘’（）()\[\]\-]+")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-_'][A-Za-z0-9]+)*|[\u4e00-\u9fff]")


@dataclass
class EditAttribution:
    category: str  # "unchanged" | "reject_rewrite" | "phonetic_fix" | "intent_refinement"
    target_text: str
    phonetic_sim: float
    lexical_overlap: float
    learned_terms: list[str]
    learned_pairs: list[tuple[str, str]]  # [(wrong_span, right_span), ...]
    reason: str = ""


def _extract_edited_segment_from_field(
    predicted_text: str,
    before_paste_field: str | None,
    after_paste_field: str | None,
    current_field: str,
) -> str | None:
    """
    利用粘贴前后的输入框快照提取锚点，从用户当前输入框全文中精确切出对应于本次粘贴句的修改后片段，
    自动剔除原本就在输入框里的历史文字，以及用户满意粘贴结果后继续往后追加的新句子。
    """
    pred = predicted_text.strip()
    cur = current_field
    if not pred or not cur or not cur.strip():
        return None

    # 若原封不动包含本次粘贴文本：说明用户对本次转写 100% 满意（即便后面又继续打字追加了新内容）
    if pred in cur:
        return pred

    prefix_anchor = ""
    suffix_anchor = ""

    if after_paste_field and pred in after_paste_field:
        idx = after_paste_field.rfind(pred)
        prefix_anchor = after_paste_field[max(0, idx - 24) : idx]
        end_idx = idx + len(pred)
        suffix_anchor = after_paste_field[end_idx : min(len(after_paste_field), end_idx + 20)]
    elif before_paste_field:
        prefix_anchor = before_paste_field[-24:]

    start_pos = 0
    if prefix_anchor:
        # 寻找最长后缀锚点匹配
        for k in range(len(prefix_anchor), max(3, len(prefix_anchor) - 16), -1):
            sub = prefix_anchor[-k:]
            p_idx = cur.rfind(sub)
            if p_idx != -1:
                start_pos = p_idx + len(sub)
                break

    end_pos = len(cur)
    if suffix_anchor:
        for k in range(len(suffix_anchor), max(3, len(suffix_anchor) - 14), -1):
            sub = suffix_anchor[:k]
            s_idx = cur.find(sub, start_pos)
            if s_idx != -1:
                end_pos = s_idx
                break

    candidate = cur[start_pos:end_pos].strip()
    if not candidate:
        return None

    # 若没有后缀锚点且用户在改完某一个词后又继续往后打了一大段新话，按句子边界裁剪与原句长度相称的前缀句群
    if not suffix_anchor and len(candidate) > int(len(pred) * 1.45) + 12:
        sentences = re.findall(r"[^。！？?!\n]+[。！？?!\n]?", candidate)
        acc = ""
        for sent in sentences:
            if len(acc) >= int(len(pred) * 0.75) and abs((len(acc) + len(sent)) - len(pred)) > abs(len(acc) - len(pred)) + 6:
                break
            acc += sent
        if acc.strip():
            candidate = acc.strip()

    return candidate


def classify_user_edit(
    raw_text: str,
    predicted_text: str,
    user_text: str,
) -> EditAttribution:
    """
    三态编辑归因核心算法：严格区分"语音错词修正"、"口语表达意图精炼"与"用户改主意重写"。
    """
    pred_s = (predicted_text or "").strip()
    user_s = (user_text or "").strip()
    raw_s = (raw_text or pred_s).strip()

    if not pred_s or not user_s:
        return EditAttribution("unchanged", pred_s, 1.0, 1.0, [], [], "empty")

    pred_norm = _PUNCT_OR_SPACE_RE.sub("", pred_s)
    user_norm = _PUNCT_OR_SPACE_RE.sub("", user_s)
    if pred_norm == user_norm:
        # 仅微调了标点或空格：若实质完全相同视为无修改
        if pred_s == user_s:
            return EditAttribution("unchanged", pred_s, 1.0, 1.0, [], [], "identical")

    # 拦截退格删字残骸：当用户发现粘贴错误按退格键逐字删除（如 'Docker。' -> 'Dock' -> 'Doc' -> 'D'）时，严禁当作修正目标入库
    if len(user_norm) <= 1:
        return EditAttribution("reject_rewrite", user_s, 0.0, 0.0, [], [], "single_char_truncation")
    if len(user_norm) < len(pred_norm) and (
        pred_norm.lower().startswith(user_norm.lower())
        or pred_norm.lower().endswith(user_norm.lower())
    ):
        # 纯前缀/后缀删减残骸（除非只是去掉了超过 6 字长句末尾的单个语气助词）
        if len(pred_norm) <= 10 or (len(pred_norm) - len(user_norm)) >= 2:
            return EditAttribution("reject_rewrite", user_s, 0.0, 0.0, [], [], "backspace_substring_remnant")

    # 计算整体跨语种音素相似度与词元重合率（关闭检索高阈值剪枝，获取真实连续相似度）
    pred_phones = text_to_unified_phones(pred_s)
    user_phones = text_to_unified_phones(user_s)
    p_sim = phonetic_similarity(pred_phones, user_phones, min_threshold=0.0)

    pred_toks = [t.lower() for t in _TOKEN_SPLIT_RE.findall(pred_s)]
    user_toks = [t.lower() for t in _TOKEN_SPLIT_RE.findall(user_s)]
    if not pred_toks or not user_toks:
        return EditAttribution("reject_rewrite", user_s, p_sim, 0.0, [], [], "no_tokens")

    pred_set = set(pred_toks)
    user_set = set(user_toks)
    overlap = len(pred_set & user_set) / float(max(1, min(len(pred_set), len(user_set))))

    # 长度暴涨超过 1.7 倍通常是用户接着往下写别的内容，非本句纠错
    if len(user_s) > max(int(len(pred_s) * 1.65) + 10, len(pred_s) + 20):
        return EditAttribution("reject_rewrite", user_s, p_sim, overlap, [], [], "length_expansion_continuation")

    # 音素与字面双低：用户删掉原话临时改主意说了另一件事，严禁入库污染模型！
    if p_sim < 0.44 and overlap < 0.42:
        return EditAttribution("reject_rewrite", user_s, p_sim, overlap, [], [], "topic_rewrite")

    # 提取局部替换块，识别同音/近音专有名词修正
    raw_units = _TOKEN_SPLIT_RE.findall(pred_s)
    usr_units = _TOKEN_SPLIT_RE.findall(user_s)
    sm = difflib.SequenceMatcher(a=[u.lower() for u in raw_units], b=[u.lower() for u in usr_units])

    learned_terms: list[str] = []
    learned_pairs: list[tuple[str, str]] = []
    all_replaces_phonetic = True
    has_meaningful_replace = False
    has_large_deletion = False

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            # 检查纯英文大小写规范化修正（如 openclaw -> OpenClaw, claude -> Claude）
            for ru, uu in zip(raw_units[i1:i2], usr_units[j1:j2]):
                if ru != uu and uu.isascii() and any("A" <= c <= "Z" for c in uu) and len(uu) >= 2:
                    has_meaningful_replace = True
                    learned_pairs.append((ru, uu))
                    learned_terms.append(uu)
            continue
        elif tag == "delete":
            del_len = sum(len(x) for x in raw_units[i1:i2])
            if del_len >= 4:
                has_large_deletion = True
        elif tag == "insert":
            ins_len = sum(len(x) for x in usr_units[j1:j2])
            if ins_len >= 5:
                all_replaces_phonetic = False
        elif tag == "replace":
            has_meaningful_replace = True
            w_span = " ".join(raw_units[i1:i2]) if all(x.isascii() for x in raw_units[i1:i2]) else "".join(raw_units[i1:i2])
            r_span = " ".join(usr_units[j1:j2]) if all(x.isascii() for x in usr_units[j1:j2]) else "".join(usr_units[j1:j2])
            # 恢复混合词中间必要的空格
            if any(x.isascii() for x in raw_units[i1:i2]) and not all(x.isascii() for x in raw_units[i1:i2]):
                w_span = " ".join(raw_units[i1:i2])
            if any(x.isascii() for x in usr_units[j1:j2]) and not all(x.isascii() for x in usr_units[j1:j2]):
                r_span = " ".join(usr_units[j1:j2])

            sub_sim = phonetic_similarity(
                text_to_unified_phones(w_span),
                text_to_unified_phones(r_span),
                min_threshold=0.0,
            )
            sk_w = consonant_skeleton(w_span) if w_span.isascii() else ""
            sk_r = consonant_skeleton(r_span) if r_span.isascii() else ""
            skel_match = bool(sk_w and sk_r and (sk_w in sk_r or sk_r in sk_w))

            if sub_sim >= 0.52 or skel_match:
                w_low = w_span.strip().lower()
                r_low = r_span.strip().lower()
                # 严禁把前缀截断残骸（如 Docker -> Dock / Doc）或受保护的常见规范词注册为全局错词规则
                is_prefix_trunc = w_span.isascii() and r_span.isascii() and len(r_low) < len(w_low) and w_low.startswith(r_low)
                is_protected_left = w_low in _PROTECTED_CANONICAL_LEFT_WORDS
                if 2 <= len(r_span) <= 28 and w_span != r_span and not is_prefix_trunc and not is_protected_left:
                    learned_pairs.append((w_span, r_span))
                    # 若修正目标是高辨识度英文专有名词（音素长度 >= 5，杜绝 Dock/Doc/sink 等短普通词污染前缀树与音素库），提炼进热词候选
                    r_phones = text_to_unified_phones(r_span)
                    if (
                        len(r_phones) >= 5
                        and r_low not in _PROTECTED_CANONICAL_LEFT_WORDS
                        and (
                            any("A" <= c <= "Z" for c in r_span)
                            or (r_span.isascii() and " " not in r_span and len(r_span) >= 5)
                        )
                    ):
                        learned_terms.append(r_span)
                else:
                    all_replaces_phonetic = False
            else:
                all_replaces_phonetic = False

    # 判定类别：
    # 1) 局部替换全部符合同音/近音规律，且未发生大段口语改口删减 -> 声学+意图双层纠错样本 (PHONETIC_FIX)
    if has_meaningful_replace and all_replaces_phonetic and not has_large_deletion and p_sim >= 0.72 and learned_pairs:
        return EditAttribution(
            "phonetic_fix",
            user_s,
            round(p_sim, 3),
            round(overlap, 3),
            learned_terms,
            learned_pairs,
            "localized_phonetic_correction",
        )

    # 2) 核心词汇与读音双高保留（必须同时满足 overlap >= 0.62 且 p_sim >= 0.68 且长度 >= 4），防止用户发送后输入下一句（如"接着提问"）混入训练集
    if overlap >= 0.62 and p_sim >= 0.68 and len(user_norm) >= 4:
        return EditAttribution(
            "intent_refinement",
            user_s,
            round(p_sim, 3),
            round(overlap, 3),
            [t for t in learned_terms if any("A" <= c <= "Z" for c in t)],
            [],
            "style_or_self_correction_refinement",
        )

    return EditAttribution("reject_rewrite", user_s, round(p_sim, 3), round(overlap, 3), [], [], "low_alignment")


def _write_wav_0600(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1) * 32767.0, -32768, 32767).astype(np.int16)
    old_umask = os.umask(0o177)
    try:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        os.chmod(path, 0o600)
    finally:
        os.umask(old_umask)


class PersonalLearningStore:
    """管理个人自进化样本 SQLite 账本、秒级动态词表沉淀、锚点重放池与粘贴后观察线程。"""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.p_dir = self.base_dir / "personalization"
        self.clips_dir = self.p_dir / "clips"
        self.active_dir = self.p_dir / "active"
        self.staging_dir = self.p_dir / "staging"
        for d in (self.p_dir, self.clips_dir, self.active_dir, self.staging_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.db_path = self.p_dir / "learning.sqlite3"
        self.learned_vocab_path = self.p_dir / "learned_vocab.txt"
        self.learned_corrections_path = self.p_dir / "learned_corrections.txt"
        self.runs_log_path = self.p_dir / "training_runs.jsonl"

        self._db_lock = threading.Lock()
        self._init_db()
        self._last_utterance: dict[str, Any] | None = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._db_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_samples (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    category TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    predicted_text TEXT NOT NULL,
                    target_text TEXT NOT NULL,
                    app_name TEXT DEFAULT '',
                    window_title TEXT DEFAULT '',
                    audio_path TEXT DEFAULT '',
                    phonetic_sim REAL DEFAULT 0.0,
                    lexical_overlap REAL DEFAULT 0.0,
                    is_anchor INTEGER DEFAULT 0,
                    trained_stage1 INTEGER DEFAULT 0,
                    trained_stage2 INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS term_stats (
                    term TEXT PRIMARY KEY,
                    hits INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pair_stats (
                    wrong_span TEXT NOT NULL,
                    right_span TEXT NOT NULL,
                    app_hint TEXT DEFAULT '',
                    hits INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (wrong_span, right_span)
                );
                """
            )
            # 种子化默认防遗忘黄金锚点样本（仅首次库为空时写入）
            cur = conn.execute("SELECT COUNT(*) AS c FROM feedback_samples WHERE is_anchor = 1")
            if int(cur.fetchone()["c"]) == 0:
                now = time.time()
                default_anchors = [
                    ("anchor_1", "请你查看我现在电脑上的这个呃语音转文字的模型为什么这么快？", "请你查看我现在电脑上的这个语音转文字的模型为什么这么快？", "Antigravity"),
                    ("anchor_2", "请你告诉我前言的白盒代码审计和漏通他们是如何验证的？", "请你告诉我前沿的白盒代码审计和漏洞他们是如何验证的？", "Ghostty"),
                    ("anchor_3", "呃帮我写一段 Python 快速排序代码并解释一下时间复杂度。", "帮我写一段 Python 快速排序代码并解释一下时间复杂度。", "Antigravity"),
                    ("anchor_4", "我们在本地测试一下这个 skill 和 MCP 工具的调用延迟。", "我们在本地测试一下这个 skill 和 MCP 工具的调用延迟。", "Ghostty"),
                    ("anchor_5", "为什么我的那个 Claude Code 创建 Subagent 会有点慢呢？", "为什么我的 Claude Code 创建 Subagent 会有点慢呢？", "Antigravity"),
                    ("anchor_6", "就是说我们先把这个配置文件备份一下然后再重启服务。", "我们先把这个配置文件备份一下然后再重启服务。", "Ghostty"),
                ]
                for aid, raw_t, tgt_t, app_n in default_anchors:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO feedback_samples
                        (id, created_at, category, raw_text, predicted_text, target_text, app_name, phonetic_sim, lexical_overlap, is_anchor, trained_stage1, trained_stage2)
                        VALUES (?, ?, 'anchor', ?, ?, ?, ?, 0.95, 0.90, 1, 1, 1)
                        """,
                        (aid, now, raw_t, tgt_t, tgt_t, app_n),
                    )
            conn.commit()
        os.chmod(self.db_path, 0o600)

    def get_summary(self) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS c FROM feedback_samples WHERE is_anchor = 0").fetchone()["c"])
            untrained_s1 = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM feedback_samples WHERE is_anchor = 0 AND category = 'phonetic_fix' AND audio_path != '' AND trained_stage1 = 0"
                ).fetchone()["c"]
            )
            untrained_s2 = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM feedback_samples WHERE is_anchor = 0 AND trained_stage2 = 0"
                ).fetchone()["c"]
            )
            terms_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM term_stats").fetchone()["c"])
            pairs_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM pair_stats").fetchone()["c"])

        s1_active = (self.active_dir / "stage1_lora.safetensors").exists()
        s2_active = (self.active_dir / "stage2_adapter" / "adapters.safetensors").exists()
        last_run = None
        if self.runs_log_path.exists():
            lines = [x.strip() for x in self.runs_log_path.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
            if lines:
                try:
                    last_run = json.loads(lines[-1])
                except Exception:
                    pass
        return {
            "learned_samples": total,
            "pending_stage1_samples": untrained_s1,
            "pending_stage2_samples": untrained_s2,
            "learned_terms_count": terms_cnt,
            "learned_pairs_count": pairs_cnt,
            "stage1_lora_active": s1_active,
            "stage2_lora_active": s2_active,
            "last_training_run": last_run,
        }

    def _export_hot_files_locked(self, conn: sqlite3.Connection) -> None:
        """将已确认的高频个人术语与纠错对导出为热加载文本文件，下一句语音 <10ms 即刻生效。"""
        terms = [
            str(r["term"])
            for r in conn.execute("SELECT term FROM term_stats ORDER BY hits DESC, updated_at DESC LIMIT 80").fetchall()
            if len(text_to_unified_phones(str(r["term"]))) >= 5
            and str(r["term"]).strip().lower() not in _PROTECTED_CANONICAL_LEFT_WORDS
        ]
        # 所有个人纠错规则必须至少累计命中 >= 2 次且左侧非受保护常见规范词才导出，彻底杜绝单次误操作/退格残骸即刻污染全局
        pair_rows = conn.execute(
            "SELECT wrong_span, right_span, app_hint, hits FROM pair_stats ORDER BY hits DESC, updated_at DESC LIMIT 80"
        ).fetchall()
        corr_lines = ["# 自动从个人改字习惯学习的同音纠错规则（自动维护，亦可手动微调）"]
        for r in pair_rows:
            w, rt, app_h, hits = str(r["wrong_span"]), str(r["right_span"]), str(r["app_hint"] or ""), int(r["hits"])
            if w.strip().lower() in _PROTECTED_CANONICAL_LEFT_WORDS:
                continue
            if w.isascii() and rt.isascii() and len(rt) < len(w) and w.lower().startswith(rt.lower()):
                continue
            if hits >= 2:
                note = f" | 个人习惯 ({app_h})" if app_h else " | 个人改字热记忆"
                corr_lines.append(f"{w} => {rt}{note}")

        vocab_lines = ["# 自动从个人改字习惯学习的专属热词（自动注入前缀树与音素检索库）"] + terms
        self.learned_vocab_path.write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")
        self.learned_corrections_path.write_text("\n".join(corr_lines) + "\n", encoding="utf-8")

    def ingest_feedback(
        self,
        *,
        raw_text: str,
        predicted_text: str,
        user_text: str,
        audio_samples: np.ndarray | None = None,
        app_name: str = "",
        window_title: str = "",
    ) -> EditAttribution:
        """评估并吸纳一条用户改字/重说反馈；通过归因校验则秒级更新热词库并落盘微调样本。"""
        attr = classify_user_edit(raw_text, predicted_text, user_text)
        if attr.category in ("unchanged", "reject_rewrite"):
            return attr

        sample_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        audio_rel = ""
        if attr.category == "phonetic_fix" and audio_samples is not None and len(audio_samples) >= 4000:
            wav_path = self.clips_dir / f"{sample_id}.wav"
            try:
                _write_wav_0600(wav_path, audio_samples)
                audio_rel = str(wav_path)
            except Exception:
                audio_rel = ""

        now = time.time()
        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_samples
                (id, created_at, category, raw_text, predicted_text, target_text, app_name, window_title, audio_path, phonetic_sim, lexical_overlap, is_anchor)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    sample_id,
                    now,
                    attr.category,
                    raw_text.strip(),
                    predicted_text.strip(),
                    attr.target_text.strip(),
                    app_name,
                    window_title[:100],
                    audio_rel,
                    attr.phonetic_sim,
                    attr.lexical_overlap,
                ),
            )
            for term in attr.learned_terms:
                conn.execute(
                    """
                    INSERT INTO term_stats (term, hits, updated_at) VALUES (?, 1, ?)
                    ON CONFLICT(term) DO UPDATE SET hits = hits + 1, updated_at = excluded.updated_at
                    """,
                    (term, now),
                )
            for w_span, r_span in attr.learned_pairs:
                conn.execute(
                    """
                    INSERT INTO pair_stats (wrong_span, right_span, app_hint, hits, updated_at) VALUES (?, ?, ?, 1, ?)
                    ON CONFLICT(wrong_span, right_span) DO UPDATE SET hits = hits + 1, updated_at = excluded.updated_at
                    """,
                    (w_span, r_span, app_name, now),
                )
            if attr.learned_terms or attr.learned_pairs:
                self._export_hot_files_locked(conn)
            conn.commit()

        print(
            f"🧠 [个人自学习] 捕获有效反馈 ({attr.category} | sim={attr.phonetic_sim:.2f}): "
            f"{predicted_text!r} => {attr.target_text!r}"
            + (f" | 新学词条={attr.learned_pairs}" if attr.learned_pairs else ""),
            flush=True,
        )
        return attr

    def register_dictation_and_observe(
        self,
        *,
        raw_text: str,
        final_text: str,
        audio_samples: np.ndarray | None,
        app_name: str = "",
        window_title: str = "",
        before_paste_field: str | None = None,
        focused_ax_element: Any = None,
        watch_seconds: float = 13.5,
    ) -> None:
        """
        每次粘贴完成后异步启动 13.5 秒零打扰观察器：
        1. 检查是否属于 9 秒内对上一句同音错句的"撤销并立即重说"；
        2. 若焦点控件支持 AXValue，以 1.2 秒间隔静默跟踪用户原地改字，并在回车清空前锁定最终修改结果。
        音频数组仅在观察线程局部持有，观察结束未发生修改即自动随栈帧释放，零磁盘残留。
        """
        now = time.time()
        audio_copy = np.array(audio_samples, dtype=np.float32, copy=True) if audio_samples is not None else None

        # 1. 快速重说检测（兼容不暴露 AXValue 的终端）
        prev = self._last_utterance
        self._last_utterance = {
            "ts": now,
            "raw_text": raw_text,
            "final_text": final_text,
            "audio": audio_copy,
            "app_name": app_name,
            "window_title": window_title,
        }
        if prev is not None and (now - float(prev["ts"])) <= 9.0 and prev["app_name"] == app_name:
            prev_final = str(prev["final_text"])
            if prev_final != final_text and abs(len(prev_final) - len(final_text)) <= max(4, int(len(final_text) * 0.35)):
                re_sim = phonetic_similarity(
                    text_to_unified_phones(prev_final),
                    text_to_unified_phones(final_text),
                    min_threshold=0.0,
                )
                if 0.78 <= re_sim < 0.995:
                    # 用户在 9 秒内用几乎相同读音重说并得到了修正版
                    self.ingest_feedback(
                        raw_text=str(prev["raw_text"]),
                        predicted_text=prev_final,
                        user_text=final_text,
                        audio_samples=prev.get("audio"),
                        app_name=app_name,
                        window_title=window_title,
                    )

        if not _HAS_AX or focused_ax_element is None:
            return

        def _read_ax_val(el: Any) -> str | None:
            try:
                err, val = AX.AXUIElementCopyAttributeValue(el, "AXValue", None)
                if err == 0 and isinstance(val, str):
                    return val
            except Exception:
                pass
            return None

        def _observer_worker() -> None:
            time.sleep(0.18)
            after_paste = _read_ax_val(focused_ax_element)
            if after_paste is None or not after_paste.strip():
                return

            last_candidate: str | None = None
            history_lens: list[int] = []
            emptied_early = False
            deadline = time.monotonic() + watch_seconds
            while time.monotonic() < deadline:
                time.sleep(1.15)
                cur_val = _read_ax_val(focused_ax_element)
                if cur_val is None or not cur_val.strip():
                    emptied_early = True
                    break
                extracted = _extract_edited_segment_from_field(
                    final_text,
                    before_paste_field,
                    after_paste,
                    cur_val,
                )
                if extracted:
                    last_candidate = extracted
                    history_lens.append(len(_PUNCT_OR_SPACE_RE.sub("", extracted)))

            if last_candidate and last_candidate != final_text:
                final_norm = _PUNCT_OR_SPACE_RE.sub("", final_text)
                cand_norm = _PUNCT_OR_SPACE_RE.sub("", last_candidate)
                # 若输入框变空前呈现退格删短趋势，或最后快照仅为原句的前缀残骸（如退格删 'Docker。' 途经 'Dock'->'Doc'->'D'->''），严禁结算入库
                if emptied_early:
                    is_monotonic_shrinking = (
                        len(history_lens) >= 2
                        and all(history_lens[k] >= history_lens[k + 1] for k in range(len(history_lens) - 1))
                        and history_lens[-1] < len(final_norm)
                    )
                    is_prefix_remnant = len(cand_norm) < len(final_norm) and final_norm.lower().startswith(cand_norm.lower())
                    if len(cand_norm) <= 2 or is_prefix_remnant or is_monotonic_shrinking:
                        return
                self.ingest_feedback(
                    raw_text=raw_text,
                    predicted_text=final_text,
                    user_text=last_candidate,
                    audio_samples=audio_copy,
                    app_name=app_name,
                    window_title=window_title,
                )

        threading.Thread(target=_observer_worker, name="voxmlx-ax-edit-observer", daemon=True).start()


def capture_focused_ax_element_and_value() -> tuple[Any, str | None]:
    """粘贴前获取当前焦点非密码控件引用及粘贴前文本快照。"""
    if not _HAS_AX:
        return None, None
    try:
        if not AX.AXIsProcessTrusted():
            return None, None
        sys_wide = AX.AXUIElementCreateSystemWide()
        err, foc_el = AX.AXUIElementCopyAttributeValue(sys_wide, "AXFocusedUIElement", None)
        if err != 0 or foc_el is None:
            return None, None
        _, role = AX.AXUIElementCopyAttributeValue(foc_el, "AXRole", None)
        if "Secure" in str(role or ""):
            return None, None
        err_v, val = AX.AXUIElementCopyAttributeValue(foc_el, "AXValue", None)
        before_val = val if (err_v == 0 and isinstance(val, str)) else None
        return foc_el, before_val
    except Exception:
        return None, None
