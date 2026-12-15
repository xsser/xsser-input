#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-ASR-1.7B 向量化束搜索 + 严格非正势函数 BPE 前缀树浅层融合解码器 + 原声似然重打分器。

核心安全与数学不变量：
1. 完整单轮终止符集（`STOP_TOKEN_IDS`）：包含 `<|im_end|>`、`<|endoftext|>`、`<|im_start|>`、`<|audio_start|>`、`<|audio_end|>`
   及二次 `<asr_text>`，彻底阻断模型在句尾越界开启第二轮对话并回显系统提示词（Prompt Leakage）；
2. 严格非正单步增益上界（`step_gain <= -1e-3`，杜绝 Reward Hacking 刷分）：
   前缀树偏置仅用于弥补真实发音存在时的声学次优差距，任何 token（含命中热词）的单步有效对数得分严格 `< 0`，
   累计束得分严格单调递减，从数学上根除"长幻觉束靠连续吐出热词刷正分反超正常 EOS 束"的漏洞；
3. 精确累计偏置回滚（Exact Applied-Bonus Rollback）：按每步实际生效的 `actual_bonus` 记账，中途脱轨或词边界未闭合时
   精确扣回已加分值，还原纯声学分数；对通用常见英文词前缀（如 `Cloudflare` 的首子词 ` Cloud`）压低首步暂态分，防止误抬 `Cloud`；
4. 强声学 EOS 截断 + 合理 `max_tokens` 上界 + 温和 `repetition_penalty=1.06` + 任意长度短语循环检测（2..160 字）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from qwen3_asr_mlx.audio import load_audio, log_mel_spectrogram
from qwen3_asr_mlx.decoder import KVCache, TextDecoder
from qwen3_asr_mlx.generate import _apply_repetition_penalty, prepare_inputs
from qwen3_asr_mlx.tokenizer import (
    ASR_TEXT_TOKEN_ID,
    AUDIO_END_TOKEN_ID,
    AUDIO_START_TOKEN_ID,
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    Tokenizer,
    parse_language_and_output,
)

# 单轮语音转写全量终止 token 集合（严禁越界生成 `<|im_start|>` 新回合）
STOP_TOKEN_IDS: frozenset[int] = frozenset(
    {
        ENDOFTEXT_TOKEN_ID,   # 151643 <|endoftext|>
        IM_START_TOKEN_ID,    # 151644 <|im_start|>
        IM_END_TOKEN_ID,      # 151645 <|im_end|>
        AUDIO_START_TOKEN_ID, # 151669 <|audio_start|>
        AUDIO_END_TOKEN_ID,   # 151670 <|audio_end|>
    }
)

_LEAK_SPLIT_RE = re.compile(
    r"<\|im_(?:start|end)\|>|<\|endoftext\|>|<\|audio_(?:start|end|pad)\|>|<asr_text>",
    re.IGNORECASE,
)

# 复合热词首 token 若本身是常见普通英语词（如 Cloudflare 的 ` Cloud`），压低未闭合前的首步暂态奖励，防止抬高单字 `Cloud`
_GENERIC_PREFIX_WORDS = frozenset(
    {
        "cloud", "open", "zero", "virtual", "red", "system", "tool",
        "context", "reward", "loop", "deep", "fast", "next", "node",
        "apple", "api", "git", "web", "prompt", "flash",
    }
)


def _is_ascii_alnum(ch: str) -> bool:
    return bool(ch) and ("a" <= ch.lower() <= "z" or "0" <= ch <= "9")


class _TrieNode:
    __slots__ = ("children", "potential", "is_terminal", "word", "ends_ascii")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.potential: float = 0.0
        self.is_terminal: bool = False
        self.word: str = ""
        self.ends_ascii: bool = False


class BPEPrefixTrie:
    """编译自热词表的 BPE Token 势函数前缀树。"""

    def __init__(
        self,
        tokenizer: Tokenizer,
        vocab_terms: list[str],
        *,
        boosted_terms: set[str] | None = None,
        base_word_bonus: float = 0.40,
        boost_multiplier: float = 1.15,
    ) -> None:
        self.root = _TrieNode()
        self._token_starts_ascii: dict[int, bool] = {}
        self._tokenizer = tokenizer
        boost_low = {t.lower() for t in (boosted_terms or set())}

        for raw_term in vocab_terms:
            term = raw_term.strip()
            if len(term) < 2:
                continue
            if len(term) == 2 and not term.isupper() and term.lower() not in boost_low:
                continue

            total_bonus = base_word_bonus * (boost_multiplier if term.lower() in boost_low else 1.0)

            ends_ascii = _is_ascii_alnum(term[-1])
            for variant in (term, " " + term):
                tok_ids = tokenizer.encode(variant)
                if not tok_ids or len(tok_ids) > 8:
                    continue
                m = len(tok_ids)
                node = self.root
                for step_idx, tid in enumerate(tok_ids, start=1):
                    nxt = node.children.get(tid)
                    if nxt is None:
                        nxt = _TrieNode()
                        node.children[tid] = nxt
                    if step_idx < m:
                        piece_clean = tokenizer.decode([tid], skip_special_tokens=True).strip().lower()
                        if step_idx == 1 and piece_clean in _GENERIC_PREFIX_WORDS:
                            step_pot = total_bonus * 0.22
                        else:
                            step_pot = total_bonus * (step_idx / float(m)) * 0.65
                    else:
                        step_pot = total_bonus
                    if step_pot > nxt.potential:
                        nxt.potential = step_pot
                    node = nxt
                node.is_terminal = True
                node.word = term
                node.ends_ascii = ends_ascii

    def token_starts_ascii_alnum(self, token_id: int) -> bool:
        cached = self._token_starts_ascii.get(token_id)
        if cached is not None:
            return cached
        if token_id in STOP_TOKEN_IDS or token_id == ASR_TEXT_TOKEN_ID:
            self._token_starts_ascii[token_id] = False
            return False
        piece = self._tokenizer.decode([token_id], skip_special_tokens=True)
        val = bool(piece) and _is_ascii_alnum(piece[0])
        self._token_starts_ascii[token_id] = val
        return val


@dataclass
class _BeamHyp:
    tokens: list[int]
    score: float
    raw_acoustic_score: float
    trie_node: _TrieNode
    target_potential: float    # 当前节点理论势函数值
    applied_bonus: float       # 当前未锁定路径上实际已累加进 score 的偏置量（用于精确回滚）
    pending_boundary_check: bool
    last_char_ascii_alnum: bool
    seen_asr_tag: bool
    matched_word_counts: dict[str, int] = field(default_factory=dict)
    pending_word: str = ""
    finished: bool = False


@dataclass
class BeamASRResult:
    text: str
    language: str
    duration: float
    nbest: list[tuple[str, float]] = field(default_factory=list)
    encoder_output: Any = None
    prompted_language: str | None = None
    loop_retried: bool = False


# 覆盖 2 字短词连读重复与长达 160 字符的整句翻译死循环
_REPEAT_SHORT_RE = re.compile(r"(.{2,24}?)\1{3,}")
_REPEAT_LONG_RE = re.compile(r"(.{16,180}?)\1{2,}")


def has_degenerate_repetition(text: str) -> bool:
    if not text or len(text) < 12:
        return False
    return bool(_REPEAT_SHORT_RE.search(text) or _REPEAT_LONG_RE.search(text))


def _clone_reorder_kv_cache(cache: KVCache, beam_indices: list[int]) -> None:
    idx_arr = mx.array(beam_indices, dtype=mx.int32)
    for l_idx in range(len(cache.keys)):
        cache.keys[l_idx] = mx.take(cache.keys[l_idx], idx_arr, axis=0)
        cache.values[l_idx] = mx.take(cache.values[l_idx], idx_arr, axis=0)


def _sanitize_decoded_text(text: str) -> str:
    """防御性剥离任何特殊标签及越界回合残余。"""
    if not text:
        return ""
    clean = _LEAK_SPLIT_RE.split(text, maxsplit=1)[0].strip()
    if clean.lower().startswith("vocabulary:"):
        # 极端静音下若回显系统提示头，直接清空
        return ""
    return clean


def _decode_beam_tokens(
    tokenizer: Tokenizer,
    tokens: list[int],
    prompted_language: str | None,
) -> tuple[str, str]:
    clean: list[int] = []
    seen_tag = prompted_language is not None
    for tid in tokens:
        if tid in STOP_TOKEN_IDS:
            break
        if tid == ASR_TEXT_TOKEN_ID:
            if seen_tag:
                break
            seen_tag = True
        clean.append(tid)

    if prompted_language is not None:
        txt = tokenizer.decode(clean, skip_special_tokens=True).strip()
        return _sanitize_decoded_text(txt), prompted_language
    raw = tokenizer.decode(clean, skip_special_tokens=False)
    lang, txt = parse_language_and_output(raw)
    return _sanitize_decoded_text(txt), lang


def _vectorized_beam_generate(
    decoder: TextDecoder,
    tokenizer: Tokenizer,
    encoder_output: mx.array,
    input_ids: list[int],
    *,
    trie: BPEPrefixTrie | None,
    prompted_language: str | None,
    beam_size: int = 3,
    max_tokens: int = 256,
    repetition_penalty: float = 1.06,
    repetition_context_size: int = 100,
    acoustic_gate_margin: float = 1.65,
    root_gate_margin: float = 1.15,
) -> list[tuple[list[int], float, float]]:
    """在 MLX GPU 上执行严格单调非正增量的向量化束搜索 + BPE 前缀树浅层融合。"""
    embeddings = prepare_inputs(encoder_output, input_ids, decoder.embed_tokens)
    cache = KVCache()
    seq_len = embeddings.shape[1]
    logits = decoder(embeddings, cache=cache, is_embeds=True)
    mx.eval(logits)
    cache.offset = seq_len

    first_logits = logits[0, -1, :]
    log_probs_0 = first_logits - mx.logsumexp(first_logits)
    mx.eval(log_probs_0)
    lp0_np = np.array(log_probs_0.astype(mx.float32), copy=False)

    root = trie.root if trie is not None else _TrieNode()
    init_seen_tag = prompted_language is not None

    def _apply_capped_step(base_score: float, raw_lp: float, desired_delta: float) -> tuple[float, float]:
        """施加偏置并强制单步净变化 <= -1e-3，返回 (new_score, actual_applied_bonus)。"""
        if desired_delta <= 0.0:
            return base_score + raw_lp + desired_delta, desired_delta
        step_gain = min(-1e-3, raw_lp + desired_delta)
        actual_bonus = max(0.0, step_gain - raw_lp)
        return base_score + step_gain, actual_bonus

    def _expand_hyp(
        hyp: _BeamHyp,
        lp_vec: np.ndarray,
        top_cand_ids: np.ndarray,
    ) -> list[_BeamHyp]:
        max_lp = float(lp_vec[top_cand_ids[0]])
        gate_floor = max_lp - acoustic_gate_margin
        root_gate_floor = max_lp - min(acoustic_gate_margin, root_gate_margin)

        # 强声学 EOS 截断：当音频已结束、`<|im_end|>` 概率 >= 80% (logp >= -0.22) 时，直接收敛终止该束，禁止越界续写
        if hyp.seen_asr_tag and int(top_cand_ids[0]) in STOP_TOKEN_IDS and max_lp >= -0.22:
            eos_tid = int(top_cand_ids[0])
            adj_score = hyp.score + max_lp
            if hyp.applied_bonus > 0.0 and not hyp.trie_node.is_terminal:
                adj_score -= hyp.applied_bonus
            return [
                _BeamHyp(
                    tokens=hyp.tokens + [eos_tid],
                    score=adj_score,
                    raw_acoustic_score=hyp.raw_acoustic_score + max_lp,
                    trie_node=root,
                    target_potential=0.0,
                    applied_bonus=0.0,
                    pending_boundary_check=False,
                    last_char_ascii_alnum=False,
                    seen_asr_tag=True,
                    matched_word_counts=hyp.matched_word_counts,
                    finished=True,
                )
            ]

        cand_set = [int(t) for t in top_cand_ids]
        if trie is not None and hyp.seen_asr_tag:
            if hyp.trie_node is not root:
                for tid in hyp.trie_node.children:
                    if float(lp_vec[tid]) >= gate_floor and tid not in cand_set:
                        cand_set.append(tid)
            if hyp.trie_node is not root or not hyp.last_char_ascii_alnum:
                for tid in root.children:
                    if float(lp_vec[tid]) >= root_gate_floor and tid not in cand_set:
                        cand_set.append(tid)

        expanded: list[_BeamHyp] = []
        for tid in cand_set:
            raw_lp = float(lp_vec[tid])
            new_raw_score = hyp.raw_acoustic_score + raw_lp
            is_stop = (tid in STOP_TOKEN_IDS) or (hyp.seen_asr_tag and tid == ASR_TEXT_TOKEN_ID)

            if not hyp.seen_asr_tag or trie is None:
                seen_tag = hyp.seen_asr_tag or (tid == ASR_TEXT_TOKEN_ID)
                next_ascii = False if is_stop else (trie.token_starts_ascii_alnum(tid) if trie else False)
                expanded.append(
                    _BeamHyp(
                        tokens=hyp.tokens + [tid],
                        score=hyp.score + raw_lp,
                        raw_acoustic_score=new_raw_score,
                        trie_node=root,
                        target_potential=0.0,
                        applied_bonus=0.0,
                        pending_boundary_check=False,
                        last_char_ascii_alnum=next_ascii,
                        seen_asr_tag=seen_tag,
                        matched_word_counts=hyp.matched_word_counts,
                        finished=is_stop,
                    )
                )
                continue

            starts_ascii = False if is_stop else trie.token_starts_ascii_alnum(tid)
            base_score = hyp.score
            cur_node = hyp.trie_node
            cur_target_pot = hyp.target_potential
            cur_applied = hyp.applied_bonus
            word_counts = hyp.matched_word_counts
            cur_pending_word = hyp.pending_word

            # 1. 结算上一步词尾边界校验
            if hyp.pending_boundary_check:
                if not starts_ascii and tid not in cur_node.children:
                    # 词边界合法闭合！锁定奖励并登记该词命中次数（同一热词单句最多奖励 2 次）
                    if cur_pending_word:
                        word_counts = dict(word_counts)
                        word_counts[cur_pending_word] = word_counts.get(cur_pending_word, 0) + 1
                    cur_node = root
                    cur_target_pot = 0.0
                    cur_applied = 0.0
                    cur_pending_word = ""
                elif tid in cur_node.children and raw_lp >= gate_floor:
                    pass
                else:
                    # 词后紧跟字母拼成非词表词，全额扣回实际已加偏置
                    base_score -= cur_applied
                    cur_node = root
                    cur_target_pot = 0.0
                    cur_applied = 0.0
                    cur_pending_word = ""

            if is_stop:
                if cur_applied > 0.0 and not cur_node.is_terminal:
                    base_score -= cur_applied
                expanded.append(
                    _BeamHyp(
                        tokens=hyp.tokens + [tid],
                        score=base_score + raw_lp,
                        raw_acoustic_score=new_raw_score,
                        trie_node=root,
                        target_potential=0.0,
                        applied_bonus=0.0,
                        pending_boundary_check=False,
                        last_char_ascii_alnum=False,
                        seen_asr_tag=True,
                        matched_word_counts=word_counts,
                        finished=True,
                    )
                )
                continue

            # 2. 前缀树转移（受声学门控 + 单句总热词奖励次数 <= 8 次 + 单词 <= 2 次约束）
            total_hits = sum(word_counts.values())
            allow_bonus = total_hits < 8

            new_node = root
            new_target_pot = 0.0
            new_applied = 0.0
            new_pending_bd = False
            new_pending_word = ""

            step_floor = root_gate_floor if cur_node is root else gate_floor
            matched_child = cur_node.children.get(tid) if (allow_bonus and raw_lp >= step_floor) else None
            if matched_child is not None and word_counts.get(matched_child.word.lower(), 0) < 2:
                desired_delta = max(0.0, matched_child.potential - cur_target_pot)
                new_score, step_bonus = _apply_capped_step(base_score, raw_lp, desired_delta)
                new_node = matched_child
                new_target_pot = matched_child.potential
                new_applied = cur_applied + step_bonus
                if matched_child.is_terminal:
                    if matched_child.ends_ascii:
                        new_pending_bd = True
                        new_pending_word = matched_child.word.lower()
                    else:
                        word_counts = dict(word_counts)
                        w_key = matched_child.word.lower()
                        word_counts[w_key] = word_counts.get(w_key, 0) + 1
                        new_node = root
                        new_target_pot = 0.0
                        new_applied = 0.0
            else:
                if cur_applied > 0.0:
                    base_score -= cur_applied
                can_start_root = (not hyp.last_char_ascii_alnum) or (not starts_ascii)
                root_child = (
                    root.children.get(tid)
                    if (allow_bonus and can_start_root and raw_lp >= root_gate_floor)
                    else None
                )
                if root_child is not None and word_counts.get(root_child.word.lower(), 0) < 2:
                    new_score, step_bonus = _apply_capped_step(base_score, raw_lp, root_child.potential)
                    new_node = root_child
                    new_target_pot = root_child.potential
                    new_applied = step_bonus
                    if root_child.is_terminal:
                        if root_child.ends_ascii:
                            new_pending_bd = True
                            new_pending_word = root_child.word.lower()
                        else:
                            word_counts = dict(word_counts)
                            w_key = root_child.word.lower()
                            word_counts[w_key] = word_counts.get(w_key, 0) + 1
                            new_node = root
                            new_target_pot = 0.0
                            new_applied = 0.0
                else:
                    new_score = base_score + raw_lp

            piece = tokenizer.decode([tid], skip_special_tokens=True)
            end_ascii = _is_ascii_alnum(piece[-1]) if piece else False
            expanded.append(
                _BeamHyp(
                    tokens=hyp.tokens + [tid],
                    score=new_score,
                    raw_acoustic_score=new_raw_score,
                    trie_node=new_node,
                    target_potential=new_target_pot,
                    applied_bonus=new_applied,
                    pending_boundary_check=new_pending_bd,
                    last_char_ascii_alnum=end_ascii,
                    seen_asr_tag=True,
                    matched_word_counts=word_counts,
                    pending_word=new_pending_word,
                    finished=False,
                )
            )
        return expanded

    top_k_per_beam = max(6, beam_size * 2)
    top0_ids = np.argpartition(lp0_np, -top_k_per_beam)[-top_k_per_beam:]
    top0_ids = top0_ids[np.argsort(-lp0_np[top0_ids])]

    init_hyp = _BeamHyp(
        tokens=[],
        score=0.0,
        raw_acoustic_score=0.0,
        trie_node=root,
        target_potential=0.0,
        applied_bonus=0.0,
        pending_boundary_check=False,
        last_char_ascii_alnum=False,
        seen_asr_tag=init_seen_tag,
        finished=False,
    )
    first_cands = _expand_hyp(init_hyp, lp0_np, top0_ids)
    first_cands.sort(key=lambda h: h.score, reverse=True)

    finished_hyps: list[_BeamHyp] = []
    active_hyps: list[_BeamHyp] = []
    for h in first_cands:
        if h.finished:
            finished_hyps.append(h)
        elif len(active_hyps) < beam_size:
            active_hyps.append(h)
        if len(active_hyps) >= beam_size and len(finished_hyps) >= beam_size:
            break

    if not active_hyps:
        best = finished_hyps[0] if finished_hyps else init_hyp
        return [(best.tokens, best.score, best.raw_acoustic_score)]

    _clone_reorder_kv_cache(cache, [0] * len(active_hyps))

    for _ in range(max_tokens - 1):
        if not active_hyps:
            break
        # 因为单步得分严格 < 0，只要当前最高活跃束的累计得分已低于最佳已完成束，活跃束永远不可能反超，立即提前终止！
        if finished_hyps:
            best_fin_raw = max(h.score for h in finished_hyps)
            best_act_raw = max(h.score for h in active_hyps)
            if best_act_raw < best_fin_raw - 0.15:
                break

        last_toks = mx.array([[h.tokens[-1]] for h in active_hyps], dtype=mx.int32)
        tok_embeds = decoder.embed_tokens(last_toks)
        step_logits = decoder(tok_embeds, cache=cache, is_embeds=True)[:, -1, :]

        if repetition_penalty != 1.0:
            rows = []
            for b_i, h in enumerate(active_hyps):
                recent = h.tokens[-repetition_context_size:] if repetition_context_size > 0 else []
                rows.append(_apply_repetition_penalty(step_logits[b_i], recent, repetition_penalty))
            step_logits = mx.stack(rows, axis=0)

        step_log_probs = step_logits - mx.logsumexp(step_logits, axis=-1, keepdims=True)
        mx.eval(step_log_probs)
        lp_np = np.array(step_log_probs.astype(mx.float32), copy=False)

        all_next: list[tuple[int, _BeamHyp]] = []
        for b_i, h in enumerate(active_hyps):
            row = lp_np[b_i]
            t_ids = np.argpartition(row, -top_k_per_beam)[-top_k_per_beam:]
            t_ids = t_ids[np.argsort(-row[t_ids])]
            for nh in _expand_hyp(h, row, t_ids):
                all_next.append((b_i, nh))

        all_next.sort(key=lambda pair: pair[1].score, reverse=True)

        next_active: list[_BeamHyp] = []
        parent_indices: list[int] = []
        for b_i, nh in all_next:
            if nh.finished:
                if len(finished_hyps) < beam_size * 3:
                    finished_hyps.append(nh)
            else:
                if len(next_active) < beam_size:
                    next_active.append(nh)
                    parent_indices.append(b_i)
            if len(next_active) >= beam_size:
                break

        if not next_active:
            break
        _clone_reorder_kv_cache(cache, parent_indices)
        cache.offset += 1
        active_hyps = next_active

    # 优先从正常抵达 EOS 的 finished_hyps 中选最优（避免未闭合截断束混入）
    pool = finished_hyps if finished_hyps else active_hyps
    pool.sort(key=lambda h: h.score, reverse=True)
    return [(h.tokens, h.score, h.raw_acoustic_score) for h in pool[:beam_size]]


def transcribe_with_trie_beam(
    asr_model: Any,
    audio: str | np.ndarray,
    *,
    language: str | None = None,
    context: str | None = None,
    vocab_terms: list[str] | None = None,
    boosted_terms: set[str] | None = None,
    beam_size: int = 3,
    base_word_bonus: float = 0.40,
    repetition_penalty: float = 1.06,
) -> BeamASRResult:
    """使用 Qwen3-ASR 执行严格防越界、防刷分的向量化束搜索。"""
    if isinstance(audio, str):
        samples = load_audio(audio)
    else:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)

    if len(samples) == 0:
        return BeamASRResult(text="", language="Unknown", duration=0.0)

    duration = len(samples) / 16_000.0
    if duration > 90.0:
        res = asr_model.transcribe(
            samples,
            language=language,
            context=context,
            temperature=0.0,
            repetition_penalty=max(1.06, repetition_penalty),
        )
        txt = _sanitize_decoded_text((res.text or "").strip())
        return BeamASRResult(
            text=txt,
            language=res.language or "Unknown",
            duration=float(res.duration or duration),
            nbest=[(txt, 0.0)] if txt else [],
        )

    # 人类正常极快语速不超过 ~10 tokens/s；收紧上限防止任何静音/噪声尾段空转数百步
    max_tokens = min(448, max(48, int(duration * 12) + 28))
    lang_name = asr_model._resolve_language(language)

    mel = log_mel_spectrogram(samples)
    encoder_output = asr_model._encoder(mel)
    mx.eval(encoder_output)

    n_audio_tokens = int(encoder_output.shape[1])
    input_ids = asr_model._tokenizer.build_prompt(n_audio_tokens, lang_name, context)

    trie = (
        BPEPrefixTrie(
            asr_model._tokenizer,
            vocab_terms,
            boosted_terms=boosted_terms,
            base_word_bonus=base_word_bonus,
        )
        if vocab_terms and beam_size > 1
        else None
    )

    def _run_once(rep_pen: float) -> tuple[str, str, list[tuple[str, float]]]:
        raw_beams = _vectorized_beam_generate(
            asr_model._decoder,
            asr_model._tokenizer,
            encoder_output,
            input_ids,
            trie=trie,
            prompted_language=lang_name,
            beam_size=max(1, beam_size),
            max_tokens=max_tokens,
            repetition_penalty=rep_pen,
        )
        nbest_out: list[tuple[str, float]] = []
        seen_texts: set[str] = set()
        top_lang = lang_name or "Chinese"
        for idx, (toks, sc, _) in enumerate(raw_beams):
            txt, det_lang = _decode_beam_tokens(asr_model._tokenizer, toks, lang_name)
            if idx == 0 and det_lang:
                top_lang = det_lang
            if txt and txt not in seen_texts:
                seen_texts.add(txt)
                nbest_out.append((txt, round(sc, 3)))
        best_txt = nbest_out[0][0] if nbest_out else ""
        return best_txt, top_lang, nbest_out

    best_text, detected_lang, nbest = _run_once(repetition_penalty)
    retried = False
    if has_degenerate_repetition(best_text):
        best_text, detected_lang, nbest = _run_once(1.22)
        retried = True

    return BeamASRResult(
        text=best_text,
        language=detected_lang,
        duration=duration,
        nbest=nbest,
        encoder_output=encoder_output,
        prompted_language=detected_lang,
        loop_retried=retried,
    )


def rescore_candidates_acoustically(
    asr_model: Any,
    encoder_output: mx.array,
    language_name: str,
    candidate_texts: list[str],
) -> list[tuple[str, float, float]]:
    """无提示词中性声学似然验证器（Teacher-Forcing Acoustic Grounding）。"""
    uniq = []
    seen = set()
    for c in candidate_texts:
        cs = c.strip()
        if cs and cs not in seen:
            seen.add(cs)
            uniq.append(cs)
    if not uniq or encoder_output is None:
        return []

    tokenizer: Tokenizer = asr_model._tokenizer
    decoder: TextDecoder = asr_model._decoder
    n_audio_tokens = int(encoder_output.shape[1])
    lang = language_name if language_name and language_name != "Unknown" else "Chinese"

    prefix_ids = tokenizer.build_prompt(n_audio_tokens, lang, context=None)
    prefix_len = len(prefix_ids)
    eos_id = IM_END_TOKEN_ID

    cand_tok_lists = [tokenizer.encode(c) + [eos_id] for c in uniq]
    max_cand_len = max(len(t) for t in cand_tok_lists)
    total_len = prefix_len + max_cand_len

    prefix_embeds_1 = prepare_inputs(encoder_output, prefix_ids, decoder.embed_tokens)
    B = len(uniq)
    prefix_embeds = mx.broadcast_to(prefix_embeds_1, (B, prefix_len, prefix_embeds_1.shape[2]))

    padded_targets = np.full((B, max_cand_len), eos_id, dtype=np.int32)
    for b_i, t_list in enumerate(cand_tok_lists):
        padded_targets[b_i, : len(t_list)] = t_list

    target_embeds = decoder.embed_tokens(mx.array(padded_targets))
    full_embeds = mx.concatenate([prefix_embeds, target_embeds[:, :-1, :]], axis=1)

    logits = decoder(full_embeds, cache=None, is_embeds=True)
    pred_logits = logits[:, prefix_len - 1 : total_len - 1, :]
    log_probs = pred_logits - mx.logsumexp(pred_logits, axis=-1, keepdims=True)
    mx.eval(log_probs)
    lp_np = np.array(log_probs.astype(mx.float32), copy=False)

    scored: list[tuple[str, float, float]] = []
    for b_i, (cand, t_list) in enumerate(zip(uniq, cand_tok_lists)):
        L = len(t_list)
        sum_lp = 0.0
        for pos, tid in enumerate(t_list):
            sum_lp += float(lp_np[b_i, pos, tid])
        norm_lp = sum_lp / (L ** 0.70)
        scored.append((cand, round(sum_lp, 3), round(norm_lp, 4)))

    scored.sort(key=lambda x: x[2], reverse=True)
    return scored
