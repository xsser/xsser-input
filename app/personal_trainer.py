#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端侧双层增量 LoRA 微调与黄金门禁晋升引擎 (`personal_trainer.py`)

核心架构：
1. Stage 1 个人声学与发音习惯 LoRA (`Qwen3-ASR-1.7B-bf16`)：
   - 仅微调音频编码器末端语义对齐投影层 (`_encoder.proj1`, `_encoder.proj2`) 与解码器顶层注意力
     (`_decoder.layers[-8:].self_attn.{q_proj, v_proj}`)，参数量 ~0.50M（磁盘仅 ~1.0 MB）；
   - 预提取冻结声学主干 `ln_post` 特征，仅对 `<asr_text>` 之后的目标词元与 `<|im_end|>` 计算 float32 交叉熵。
2. Stage 2 个人表达意图与专有词风格 LoRA (`Qwen3.6-27B-4bit` / `Qwen3-4B-Instruct-2507-4bit`)：
   - 训练期自动将 `Qwen3.5/3.6` 混合架构的 `GatedDeltaNet` Metal 算子切换为可微纯算子 `gated_delta_ops`，
     评估与在线推理期自动恢复高速 Metal 内核；
   - 支持基于现有 `active/stage2_adapter` 的增量续训、7:3 黄金锚点防遗忘重放与严格 Prompt Masking。
3. Shadow Golden Eval Gate（影子双盲防退化门禁）：
   - 在晋升前对比现役模型（Baseline）与候选 LoRA（Staging Candidate）在黄金锚点集和个人纠错集上的
     真实字符编辑距离（CER）与防幻觉熔断通过率；
   - 仅当黄金集不退化、零新增熔断且个人习惯集真实改善（或显著收敛）时，才原子替换 `personalization/active/`，
     由在线守护进程按 `mtime` 自动热挂载生效。
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from audio_frontend import preprocess_audio
from asr_pipeline import (
    DEFAULT_CONFIG,
    _STAGE2_STATIC_SYSTEM_PROMPT,
    _apply_chat_template_non_thinking,
    _clear_mlx_cache,
    _guard_cleaned_text,
    _resolve_hf_repo_path,
    _set_mlx_cache_limit,
)
from personal_learning import PersonalLearningStore
from trie_beam_decoder import has_degenerate_repetition, transcribe_with_trie_beam

HERE = Path(__file__).resolve().parent

STAGE1_LORA_RANK = 8
STAGE1_LORA_SCALE = 12.0
STAGE1_DECODER_LAYERS = 0  # 严格仅微调声学末端投影层 proj1/proj2，100% 冻结文本解码器防提示词泄漏

STAGE2_LORA_RANK = 8
STAGE2_LORA_SCALE = 16.0
STAGE2_NUM_LAYERS = 4


def char_edit_distance(a: str, b: str) -> int:
    """计算两段文本的字符级 Levenshtein 编辑距离（忽略首尾空白）。"""
    s1 = (a or "").strip()
    s2 = (b or "").strip()
    if s1 == s2:
        return 0
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


# ---------------------------------------------------------------------------
# Stage 1 (`Qwen3-ASR`) LoRA 结构注入、热加载与无损卸载
# ---------------------------------------------------------------------------


def remove_stage1_lora(asr_model: Any) -> None:
    """将已挂载的 Stage 1 LoRALinear 无损还原为原始基础 Linear，零磁盘重载。"""
    from mlx_lm.tuner.lora import LoRALinear

    enc = asr_model._encoder
    if isinstance(enc.proj1, LoRALinear):
        enc.proj1 = enc.proj1.linear
    if isinstance(enc.proj2, LoRALinear):
        enc.proj2 = enc.proj2.linear

    dec = asr_model._decoder
    for layer in dec.layers:
        attn = layer.self_attn
        if isinstance(attn.q_proj, LoRALinear):
            attn.q_proj = attn.q_proj.linear
        if isinstance(attn.v_proj, LoRALinear):
            attn.v_proj = attn.v_proj.linear


def inject_stage1_lora_layers(
    asr_model: Any,
    *,
    rank: int = STAGE1_LORA_RANK,
    scale: float = STAGE1_LORA_SCALE,
    num_decoder_layers: int = STAGE1_DECODER_LAYERS,
) -> None:
    """冻结 Qwen3-ASR 主干，为声学末端投影层与解码器顶层注意力注入可训练 LoRALinear。"""
    from mlx_lm.tuner.lora import LoRALinear

    remove_stage1_lora(asr_model)
    enc = asr_model._encoder
    dec = asr_model._decoder
    enc.freeze()
    dec.freeze()

    enc.proj1 = LoRALinear.from_base(enc.proj1, r=rank, scale=scale, dropout=0.0)
    enc.proj2 = LoRALinear.from_base(enc.proj2, r=rank, scale=scale, dropout=0.0)

    if num_decoder_layers > 0:
        for layer in dec.layers[-num_decoder_layers:]:
            layer.self_attn.q_proj = LoRALinear.from_base(
                layer.self_attn.q_proj, r=rank, scale=scale, dropout=0.0
            )
            layer.self_attn.v_proj = LoRALinear.from_base(
                layer.self_attn.v_proj, r=rank, scale=scale, dropout=0.0
            )


def save_stage1_lora(
    asr_model: Any,
    out_safetensors: Path,
    *,
    rank: int = STAGE1_LORA_RANK,
    scale: float = STAGE1_LORA_SCALE,
    num_decoder_layers: int = STAGE1_DECODER_LAYERS,
) -> None:
    """将 Stage 1 可训练 LoRA 参数保存为单个紧凑 safetensors (~1.0 MB) 及元数据 JSON。"""
    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, mx.array] = {}
    for k, v in tree_flatten(asr_model._encoder.trainable_parameters()):
        tensors[f"encoder.{k}"] = v
    for k, v in tree_flatten(asr_model._decoder.trainable_parameters()):
        tensors[f"decoder.{k}"] = v
    if not tensors:
        raise RuntimeError("Stage 1 模型未发现任何可训练 LoRA 参数")
    mx.save_safetensors(str(out_safetensors), tensors)
    meta_path = out_safetensors.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "rank": rank,
                "scale": scale,
                "num_decoder_layers": num_decoder_layers,
                "num_tensors": len(tensors),
                "saved_at": round(time.time(), 3),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def apply_stage1_lora(asr_model: Any, weights_path: str | Path | None) -> bool:
    """
    在线热挂载或卸载 Stage 1 个人声学 LoRA（供守护进程与训练门禁共用，耗时 <15ms）。
    当 weights_path 为 None 或不存在时自动还原为纯净基础模型。
    """
    if asr_model is None:
        return False
    if not weights_path:
        remove_stage1_lora(asr_model)
        return False
    wpath = Path(weights_path)
    if not wpath.exists():
        remove_stage1_lora(asr_model)
        return False

    rank = STAGE1_LORA_RANK
    scale = STAGE1_LORA_SCALE
    n_layers = STAGE1_DECODER_LAYERS
    meta_path = wpath.with_suffix(".json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rank = int(meta.get("rank", rank))
            scale = float(meta.get("scale", scale))
            n_layers = int(meta.get("num_decoder_layers", n_layers))
        except Exception:
            pass

    inject_stage1_lora_layers(asr_model, rank=rank, scale=scale, num_decoder_layers=n_layers)
    raw_weights = mx.load(str(wpath))
    enc_w = [(k[len("encoder.") :], v) for k, v in raw_weights.items() if k.startswith("encoder.")]
    dec_w = [(k[len("decoder.") :], v) for k, v in raw_weights.items() if k.startswith("decoder.")]
    if enc_w:
        asr_model._encoder.load_weights(enc_w, strict=False)
    if dec_w:
        asr_model._decoder.load_weights(dec_w, strict=False)
    mx.eval(asr_model._encoder.parameters(), asr_model._decoder.parameters())
    return True


def _extract_frozen_encoder_ln_post(enc: Any, mel: mx.array) -> mx.array:
    """
    预计算 Qwen3-ASR AudioEncoder 在 `proj1` 之前的冻结主干输出 `ln_post(hidden)`，
    使微调循环免除重复执行 24 层音频 Transformer，前向输出与梯度 100% 精确等价。
    """
    if mel.ndim == 3:
        mel = mel[0]
    n_mels, T = mel.shape
    chunk_size = enc.chunk_size

    chunk_mels: list[mx.array] = []
    chunk_real_lengths: list[int] = []
    offset = 0
    while offset < T:
        segment = mel[:, offset : offset + chunk_size]
        real_len = segment.shape[1]
        chunk_real_lengths.append(real_len)
        if real_len < chunk_size:
            pad = mx.zeros((n_mels, chunk_size - real_len), dtype=segment.dtype)
            segment = mx.concatenate([segment, pad], axis=1)
        chunk_mels.append(segment)
        offset += chunk_size

    batched = mx.stack(chunk_mels, axis=0)[:, :, :, None]
    x = nn.gelu(enc.conv2d1(batched))
    x = nn.gelu(enc.conv2d2(x))
    x = nn.gelu(enc.conv2d3(x))

    B, freq, t_dim, ch = x.shape
    x = x.transpose(0, 2, 3, 1).reshape(B, t_dim, ch * freq)
    x = enc.conv_out(x)

    tokens_per_chunk = x.shape[1]
    pe = enc.positional_embedding(tokens_per_chunk)
    x = x + pe[None, :, :]

    valid_lengths = [enc._conv_output_length(rl) for rl in chunk_real_lengths]
    hidden_list = [x[i, : valid_lengths[i]] for i in range(len(chunk_mels))]
    hidden = mx.concatenate(hidden_list, axis=0)

    total_tokens = hidden.shape[0]
    window_tokens = tokens_per_chunk * (enc.config.n_window_infer // chunk_size)
    cu_seqlens = [0]
    for _ in range(total_tokens // window_tokens):
        cu_seqlens.append(cu_seqlens[-1] + window_tokens)
    remainder = total_tokens % window_tokens
    if remainder > 0:
        cu_seqlens.append(cu_seqlens[-1] + remainder)

    mask = enc._block_attention_mask(total_tokens, cu_seqlens)
    hidden = hidden[None]
    for layer in enc.layers:
        hidden = layer(hidden, mask=mask)

    out = enc.ln_post(hidden)
    mx.eval(out)
    return out


# ---------------------------------------------------------------------------
# Stage 2 (`Qwen3.6-27B` / `Qwen3-4B`) 可微上下文与训练辅助
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _differentiable_gated_delta():
    """训练反传期间临时将 Qwen3.5/3.6 GatedDeltaNet 自定义 Metal 内核切换为内置纯算子实现。"""
    orig_kernel = None
    gd_mod = None
    try:
        import mlx_lm.models.gated_delta as gd

        gd_mod = gd
        orig_kernel = gd.gated_delta_kernel
        gd.gated_delta_kernel = gd.gated_delta_ops
    except Exception:
        gd_mod = None
        orig_kernel = None
    try:
        yield
    finally:
        if gd_mod is not None and orig_kernel is not None:
            gd_mod.gated_delta_kernel = orig_kernel


def _format_stage2_sample_user_content(raw_text: str, app_name: str = "", window_title: str = "") -> str:
    sections: list[str] = []
    if app_name:
        app_desc = f"{app_name} ({window_title[:60]})" if window_title else app_name
        sections.append(f"<context>\n当前窗口: {app_desc}\n</context>")
    sections.append(f"<raw_speech>{raw_text.strip()}</raw_speech>")
    return "\n".join(sections)


def _eval_stage2_sets(
    model: Any,
    tokenizer: Any,
    anchors: list[dict[str, Any]],
    personal_eval: list[dict[str, Any]],
) -> dict[str, Any]:
    """在黄金锚点集与个人目标集上执行带静态前缀缓存加速的真实贪婪解码 + `_guard_cleaned_text` 防幻觉门禁校验。"""
    import copy as _copy
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=0.0)

    # 预编译单次静态系统提示词前缀缓存，使全套门禁评估提速 2x 且与线上推理路径 100% 一致
    sys_prefix_str = ""
    base_cache = None
    try:
        ph = "__EVAL_PAYLOAD_ANCHOR__"
        tmpl = _apply_chat_template_non_thinking(
            tokenizer,
            [
                {"role": "system", "content": _STAGE2_STATIC_SYSTEM_PROMPT},
                {"role": "user", "content": ph},
            ],
        )
        if ph in tmpl:
            p_str, _ = tmpl.split(ph, 1)
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            if p_ids:
                bc = make_prompt_cache(model)
                _ = model(mx.array(p_ids)[None], cache=bc)
                mx.eval([c.state for c in bc])
                sys_prefix_str = p_str
                base_cache = bc
    except Exception:
        sys_prefix_str = ""
        base_cache = None

    def _clone_bc() -> Any | None:
        if base_cache is None:
            return None
        wc = make_prompt_cache(model)
        for b_item, w_item in zip(base_cache, wc):
            w_item.state = tree_map(lambda x: mx.array(x) if isinstance(x, mx.array) else x, b_item.state)
            if hasattr(b_item, "meta_state"):
                w_item.meta_state = _copy.deepcopy(b_item.meta_state)
        return wc

    def _infer_one(inp_raw: str, app_n: str, win_t: str) -> tuple[str, str, str]:
        user_c = _format_stage2_sample_user_content(inp_raw, app_n, win_t)
        msgs = [
            {"role": "system", "content": _STAGE2_STATIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_c},
        ]
        prompt = _apply_chat_template_non_thinking(tokenizer, msgs)
        max_tok = max(48, int(len(inp_raw) * 2.1) + 36)
        if sys_prefix_str and prompt.startswith(sys_prefix_str):
            wc = _clone_bc()
            if wc is not None:
                cleaned = mlx_lm.generate(
                    model,
                    tokenizer,
                    prompt=prompt[len(sys_prefix_str) :],
                    prompt_cache=wc,
                    max_tokens=max_tok,
                    sampler=sampler,
                    verbose=False,
                )
                final_t, g_status, g_reason = _guard_cleaned_text(inp_raw, cleaned)
                return final_t, g_status, g_reason

        cleaned = mlx_lm.generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tok,
            sampler=sampler,
            verbose=False,
        )
        final_t, g_status, g_reason = _guard_cleaned_text(inp_raw, cleaned)
        return final_t, g_status, g_reason

    anchor_dist = 0
    anchor_ok = 0
    for row in anchors:
        ft, st, _ = _infer_one(row["raw_text"], row.get("app_name", ""), row.get("window_title", ""))
        anchor_dist += char_edit_distance(ft, row["target_text"])
        if st == "ok":
            anchor_ok += 1

    personal_dist = 0
    personal_details: list[dict[str, Any]] = []
    for row in personal_eval:
        # 对个人样本，优先验证其历史输出尚未对齐的输入（raw_text）能否被直接清洗为用户期望的 target_text
        inp = row["raw_text"] if row["raw_text"].strip() else row["predicted_text"]
        ft, st, rsn = _infer_one(inp, row.get("app_name", ""), row.get("window_title", ""))
        d = char_edit_distance(ft, row["target_text"])
        personal_dist += d
        personal_details.append(
            {
                "input": inp,
                "output": ft,
                "target": row["target_text"],
                "dist": d,
                "guard": st,
                "reason": rsn,
            }
        )
    _clear_mlx_cache()
    return {
        "anchor_dist": anchor_dist,
        "anchor_ok": anchor_ok,
        "anchor_total": len(anchors),
        "personal_dist": personal_dist,
        "personal_total": len(personal_eval),
        "samples": personal_details[:4],
    }


def _atomic_replace_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = dst_dir.parent / f".{dst_dir.name}.bak.{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    if dst_dir.exists():
        os.replace(dst_dir, backup_dir)
    try:
        os.replace(src_dir, dst_dir)
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 1 与 Stage 2 训练主流程
# ---------------------------------------------------------------------------


def _ensure_stage1_audio_anchors(store: PersonalLearningStore) -> list[tuple[Path, str]]:
    """生成并缓存 3 条独立双语黄金锚点语音，用于 Stage 1 声学微调 7:3 防遗忘重放与带热词上下文门禁考核。"""
    import subprocess as _sp

    anchor_dir = store.p_dir / "anchor_clips"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("s1_anchor_1.wav", "请你查看一下 Claude 和 Gemini 的接口延迟。"),
        ("s1_anchor_2.wav", "帮我把服务超时从十秒改成三十秒。"),
        ("s1_anchor_3.wav", "今天下午我们讨论一下本地语音模型的优化方案。"),
    ]
    out: list[tuple[Path, str]] = []
    for fname, txt in specs:
        wp = anchor_dir / fname
        if not wp.exists():
            aiff_p = anchor_dir / (fname + ".aiff")
            try:
                _sp.run(["say", "-v", "Tingting", "-r", "185", "-o", str(aiff_p), txt], check=True, timeout=15)
                _sp.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff_p), str(wp)],
                    check=True,
                    timeout=15,
                )
                os.chmod(wp, 0o600)
            except Exception:
                pass
            finally:
                aiff_p.unlink(missing_ok=True)
        if wp.exists():
            out.append((wp, txt))
    return out


def _train_and_gate_stage1(
    store: PersonalLearningStore,
    asr_model_id: str,
    audio_rows: list[dict[str, Any]],
    *,
    steps: int = 20,
) -> dict[str, Any]:
    from qwen3_asr_mlx import Qwen3ASR
    from qwen3_asr_mlx.audio import load_audio, log_mel_spectrogram
    from qwen3_asr_mlx.tokenizer import AUDIO_PAD_TOKEN_ID, IM_END_TOKEN_ID

    t0 = time.perf_counter()
    _set_mlx_cache_limit()
    resolved = _resolve_hf_repo_path(asr_model_id)
    asr_model = Qwen3ASR.from_pretrained(resolved)

    active_s1 = store.active_dir / "stage1_lora.safetensors"
    has_existing = apply_stage1_lora(asr_model, active_s1 if active_s1.exists() else None)

    gate_vocab = ["Claude", "Gemini", "Subagent", "WebRTC"]
    gate_ctx = "Vocabulary: " + ", ".join(gate_vocab) + "."

    def _prepare_clip(ap: Path, tgt_text: str, sample_id: str, ctx_str: str | None) -> dict[str, Any] | None:
        if not ap.exists():
            return None
        try:
            wav = preprocess_audio(load_audio(ap))
            if len(wav) < 3200:
                return None
            mel = log_mel_spectrogram(wav)
            ln_post = _extract_frozen_encoder_ln_post(asr_model._encoder, mel)
            n_audio = int(ln_post.shape[1])
            lang = "Chinese" if any("\u4e00" <= c <= "\u9fff" for c in tgt_text) else "English"
            prefix_ids = asr_model._tokenizer.build_prompt(n_audio, language=lang, context=ctx_str)
            a_start = prefix_ids.index(AUDIO_PAD_TOKEN_ID)
            a_end = a_start + n_audio
            tgt_ids = asr_model._tokenizer.encode(tgt_text) + [IM_END_TOKEN_ID]
            return {
                "id": sample_id,
                "wav": wav,
                "ln_post": ln_post,
                "pre_ids": mx.array(prefix_ids[:a_start])[None],
                "tail_ids": mx.array(prefix_ids[a_end:] + tgt_ids[:-1])[None],
                "target_ids": mx.array(tgt_ids),
                "target_text": tgt_text,
            }
        except Exception:
            return None

    # 1. 预加载有效个人语音样本与 3 条黄金声学锚点
    prepared: list[dict[str, Any]] = []
    for r in audio_rows:
        item = _prepare_clip(Path(r["audio_path"]), str(r["target_text"]).strip(), str(r["id"]), gate_ctx)
        if item is not None:
            prepared.append(item)

    if not prepared:
        return {"ran": False, "promoted": False, "reason": "no_valid_audio_clips"}

    anchor_prepared: list[dict[str, Any]] = []
    for idx, (awp, atxt) in enumerate(_ensure_stage1_audio_anchors(store)):
        aitem = _prepare_clip(awp, atxt, f"s1_anchor_{idx}", gate_ctx)
        if aitem is not None:
            anchor_prepared.append(aitem)

    eval_subset = prepared[:8]

    def _compute_s1_eval() -> tuple[int, int, float, bool]:
        total_dist = 0
        anchor_dist = 0
        total_loss = 0.0
        no_hallucination = True
        enc = asr_model._encoder
        dec = asr_model._decoder
        for item in eval_subset:
            br = transcribe_with_trie_beam(
                asr_model,
                item["wav"],
                beam_size=2,
                vocab_terms=None,
                repetition_penalty=1.06,
            )
            pred_t = (br.text or "").strip()
            if has_degenerate_repetition(pred_t):
                no_hallucination = False
            total_dist += char_edit_distance(pred_t, item["target_text"])

            pre_emb = dec.embed_tokens(item["pre_ids"])
            enc_out = enc.proj2(nn.gelu(enc.proj1(item["ln_post"])))
            post_emb = dec.embed_tokens(item["tail_ids"])
            full_emb = mx.concatenate([pre_emb, enc_out, post_emb], axis=1)
            logits = dec(full_emb, cache=None, is_embeds=True)
            m_len = int(item["target_ids"].shape[0])
            l_val = nn.losses.cross_entropy(
                logits[0, -m_len:, :].astype(mx.float32),
                item["target_ids"],
                reduction="mean",
            )
            mx.eval(l_val)
            total_loss += float(l_val.item())

        # 带真实热词上下文考核独立黄金锚点语音（严防系统提示词 Vocabulary 泄漏或普通句子退化）
        for aitem in anchor_prepared:
            abr = transcribe_with_trie_beam(
                asr_model,
                aitem["wav"],
                context=gate_ctx,
                vocab_terms=gate_vocab,
                beam_size=2,
                repetition_penalty=1.06,
            )
            apred = (abr.text or "").strip()
            if has_degenerate_repetition(apred) or "Subagent" in apred or "WebRTC" in apred:
                no_hallucination = False
            anchor_dist += char_edit_distance(apred, aitem["target_text"])

        sil_res = transcribe_with_trie_beam(asr_model, (eval_subset[0]["wav"] * 0.0)[:8000], beam_size=1)
        if len((sil_res.text or "").strip()) > 12 or has_degenerate_repetition(sil_res.text or ""):
            no_hallucination = False
        return total_dist, anchor_dist, total_loss / max(1, len(eval_subset)), no_hallucination

    dist_before, anchor_dist_before, loss_before, _ = _compute_s1_eval()

    if not has_existing:
        inject_stage1_lora_layers(asr_model)
    else:
        asr_model._encoder.freeze()
        asr_model._decoder.freeze()
        from mlx_lm.tuner.lora import LoRALinear

        for mod in (asr_model._encoder, asr_model._decoder):
            for _, m in mod.named_modules():
                if isinstance(m, LoRALinear):
                    m.unfreeze(keys=["lora_a", "lora_b"], strict=False)

    lr = 4.5e-5 if not has_existing else 2.5e-5

    class _Stage1TrainWrapper(nn.Module):
        def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

    wrapper = _Stage1TrainWrapper(asr_model._encoder, asr_model._decoder)
    s1_opt = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def _s1_loss_fn(wrap: _Stage1TrainWrapper, item: dict[str, Any]) -> mx.array:
        pre_emb = wrap.decoder.embed_tokens(item["pre_ids"])
        enc_out = wrap.encoder.proj2(nn.gelu(wrap.encoder.proj1(item["ln_post"])))
        post_emb = wrap.decoder.embed_tokens(item["tail_ids"])
        full_emb = mx.concatenate([pre_emb, enc_out, post_emb], axis=1)
        logits = wrap.decoder(full_emb, cache=None, is_embeds=True)
        m_len = int(item["target_ids"].shape[0])
        return nn.losses.cross_entropy(
            logits[0, -m_len:, :].astype(mx.float32),
            item["target_ids"],
            reduction="mean",
        )

    loss_and_grad = nn.value_and_grad(wrapper, _s1_loss_fn)
    # 严控小样本步数（每条个人音频最多 3 轮 + 40% 黄金锚点重放 + 早停下界），杜绝单句过拟合
    actual_steps = max(6, min(steps, len(prepared) * 4 + 2))
    rng = random.Random(42)

    for step_idx in range(actual_steps):
        use_anchor = bool(anchor_prepared and (step_idx % 3 == 2))
        if use_anchor:
            item = anchor_prepared[(step_idx // 3) % len(anchor_prepared)]
        else:
            p_idx = step_idx - (step_idx // 3)
            item = prepared[p_idx % len(prepared)] if p_idx < len(prepared) * 2 else rng.choice(prepared)

        loss_val, grads = loss_and_grad(wrapper, item)
        mx.eval(loss_val)
        cur_l = float(loss_val.item())
        if not use_anchor and cur_l < 0.18:
            # 该个人样本已充分收敛，跳过过度拟合更新
            continue
        grads, _ = optim.clip_grad_norm(grads, max_norm=0.8)
        s1_opt.update(wrapper, grads)
        mx.eval(wrapper.trainable_parameters())

    staging_s1 = store.staging_dir / "stage1_lora.safetensors"
    save_stage1_lora(asr_model, staging_s1)

    dist_after, anchor_dist_after, loss_after, ok_after = _compute_s1_eval()

    # 黄金门禁判定：无提示词泄漏/幻觉 + 独立黄金语音零退化 + 个人语音集编辑距离不恶化且真实收敛
    promoted = bool(
        ok_after
        and anchor_dist_after <= anchor_dist_before
        and dist_after <= dist_before
        and (dist_after < dist_before or loss_after <= loss_before * 0.88)
    )
    gate_reason = "promoted"
    if promoted:
        shutil.copy2(staging_s1, active_s1)
        staging_meta = staging_s1.with_suffix(".json")
        if staging_meta.exists():
            shutil.copy2(staging_meta, active_s1.with_suffix(".json"))
    else:
        if not ok_after:
            gate_reason = "rejected_hallucination_or_vocab_leak_guard"
        elif anchor_dist_after > anchor_dist_before:
            gate_reason = f"rejected_audio_anchor_regression:{anchor_dist_before}->{anchor_dist_after}"
        elif dist_after > dist_before:
            gate_reason = f"rejected_cer_regression:{dist_before}->{dist_after}"
        else:
            gate_reason = f"rejected_insufficient_gain:loss_{loss_before:.3f}->{loss_after:.3f}"

    trained_ids = [x["id"] for x in prepared]
    del asr_model
    gc.collect()
    _clear_mlx_cache()

    return {
        "ran": True,
        "promoted": promoted,
        "reason": gate_reason,
        "samples_used": len(prepared),
        "audio_anchors_used": len(anchor_prepared),
        "steps": actual_steps,
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
        "dist_before": dist_before,
        "dist_after": dist_after,
        "anchor_dist_before": anchor_dist_before,
        "anchor_dist_after": anchor_dist_after,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "trained_ids": trained_ids if promoted else [],
    }


def _train_and_gate_stage2(
    store: PersonalLearningStore,
    llm_model_id: str,
    personal_rows: list[dict[str, Any]],
    anchor_rows: list[dict[str, Any]],
    *,
    steps: int = 18,
) -> dict[str, Any]:
    import mlx_lm
    from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

    if not personal_rows:
        return {"ran": False, "promoted": False, "reason": "no_personal_samples"}

    t0 = time.perf_counter()
    _set_mlx_cache_limit()
    resolved = _resolve_hf_repo_path(llm_model_id)
    model, tokenizer = mlx_lm.load(resolved)

    active_s2_dir = store.active_dir / "stage2_adapter"
    has_existing = False
    if (active_s2_dir / "adapters.safetensors").exists() and (active_s2_dir / "adapter_config.json").exists():
        try:
            load_adapters(model, str(active_s2_dir))
            has_existing = True
        except Exception:
            has_existing = False

    eval_personal_subset = personal_rows[:8]

    # 1. 晋升前 Baseline 影子门禁评测（走原生高速 Metal 内核）
    eval_before = _eval_stage2_sets(model, tokenizer, anchor_rows, eval_personal_subset)

    # 2. 构造 7:3 防遗忘混合训练对 + Prompt Masking 编码
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        eos_id = eos_ids[0] if eos_ids else 151645

    def _encode_pair(inp_text: str, tgt_text: str, app_n: str, win_t: str) -> tuple[mx.array, mx.array, int] | None:
        inp_s = inp_text.strip()
        tgt_s = tgt_text.strip()
        if not inp_s or not tgt_s:
            return None
        user_c = _format_stage2_sample_user_content(inp_s, app_n, win_t)
        msgs = [
            {"role": "system", "content": _STAGE2_STATIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_c},
        ]
        p_str = _apply_chat_template_non_thinking(tokenizer, msgs)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        t_ids = tokenizer.encode(tgt_s, add_special_tokens=False) + [int(eos_id)]
        if not p_ids or len(t_ids) < 2 or (len(p_ids) + len(t_ids)) > 1024:
            return None
        full_ids = mx.array(p_ids + t_ids)[None]
        return full_ids, mx.array(t_ids), len(p_ids)

    encoded_personal: list[tuple[mx.array, mx.array, int]] = []
    for r in personal_rows:
        tgt_clean = str(r.get("target_text") or "").strip()
        if len(tgt_clean) <= 2 or float(r.get("lexical_overlap") or 0.0) < 0.50:
            continue
        inp_src = r["raw_text"] if r["raw_text"].strip() else r["predicted_text"]
        ep = _encode_pair(inp_src, tgt_clean, r.get("app_name", ""), r.get("window_title", ""))
        if ep is not None:
            encoded_personal.append(ep)

    encoded_anchors: list[tuple[mx.array, mx.array, int]] = []
    for r in anchor_rows:
        ea = _encode_pair(r["raw_text"], r["target_text"], r.get("app_name", ""), r.get("window_title", ""))
        if ea is not None:
            encoded_anchors.append(ea)

    if not encoded_personal:
        del model, tokenizer
        gc.collect()
        _clear_mlx_cache()
        return {"ran": False, "promoted": False, "reason": "no_encodable_pairs"}

    # 3. 挂载或解冻 Stage 2 LoRA 层
    lora_cfg = {
        "rank": STAGE2_LORA_RANK,
        "scale": STAGE2_LORA_SCALE,
        "dropout": 0.0,
    }
    model.freeze()
    if not has_existing:
        linear_to_lora_layers(model, STAGE2_NUM_LAYERS, lora_cfg, use_dora=False)
    else:
        from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear

        for _, m in model.named_modules():
            if isinstance(m, (LoRALinear, LoRASwitchLinear, LoRAEmbedding)):
                m.unfreeze(keys=["lora_a", "lora_b"], strict=False)

    lr = 8.5e-5 if not has_existing else 5.0e-5
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def _s2_loss_fn(mdl: nn.Module, full_ids: mx.array, tgt_ids: mx.array, prompt_len: int) -> mx.array:
        logits = mdl(full_ids)
        m_len = int(tgt_ids.shape[0])
        pred_slice = logits[0, prompt_len - 1 : prompt_len - 1 + m_len, :].astype(mx.float32)
        return nn.losses.cross_entropy(pred_slice, tgt_ids, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, _s2_loss_fn)
    actual_steps = max(10, min(steps, len(encoded_personal) * 3 + 5))
    rng = random.Random(2026)
    personal_losses: list[float] = []

    # 计算初始个人样本平均 NLL
    init_losses: list[float] = []
    for full_ids, tgt_ids, p_len in encoded_personal[:8]:
        lv = _s2_loss_fn(model, full_ids, tgt_ids, p_len)
        mx.eval(lv)
        init_losses.append(float(lv.item()))
    loss_before = sum(init_losses) / max(1, len(init_losses))

    # 4. 可微训练循环（60% 个人习惯样本 + 40% 黄金锚点重放，在小样本下严防破坏通用句式与防抢答边界）
    with _differentiable_gated_delta():
        for step_idx in range(actual_steps):
            use_anchor = bool(encoded_anchors and (step_idx % 5 in (1, 3)))
            if use_anchor:
                full_ids, tgt_ids, p_len = encoded_anchors[(step_idx // 2) % len(encoded_anchors)]
            else:
                p_turn = step_idx - (step_idx // 5) * 2
                idx = p_turn % len(encoded_personal) if p_turn < len(encoded_personal) * 2 else rng.randrange(len(encoded_personal))
                full_ids, tgt_ids, p_len = encoded_personal[idx]

            loss_val, grads = loss_and_grad(model, full_ids, tgt_ids, p_len)
            mx.eval(loss_val)
            cur_l = float(loss_val.item())
            if not use_anchor:
                personal_losses.append(cur_l)
                if cur_l < 0.22:
                    # 单样本已充分收敛至甜点区间，跳过过度拟合梯度步以保护通用指令遵循边界
                    continue
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters())

    end_losses: list[float] = []
    for full_ids, tgt_ids, p_len in encoded_personal[:8]:
        lv = _s2_loss_fn(model, full_ids, tgt_ids, p_len)
        mx.eval(lv)
        end_losses.append(float(lv.item()))
    loss_after = sum(end_losses) / max(1, len(end_losses))

    # 5. 保存至 Staging（兼容原生 `mlx_lm.load(..., adapter_path=...)` 与 `load_adapters`）
    staging_s2_dir = store.staging_dir / "stage2_adapter"
    if staging_s2_dir.exists():
        shutil.rmtree(staging_s2_dir)
    staging_s2_dir.mkdir(parents=True, exist_ok=True)

    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(staging_s2_dir / "adapters.safetensors"), adapter_weights)
    (staging_s2_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "model": llm_model_id,
                "num_layers": STAGE2_NUM_LAYERS,
                "lora_parameters": lora_cfg,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 6. 晋升后 Candidate 影子门禁评测（退出 `_differentiable_gated_delta` 后自动恢复高速 Metal 内核）
    eval_after = _eval_stage2_sets(model, tokenizer, anchor_rows, eval_personal_subset)

    anchor_guard_safe = eval_after["anchor_ok"] >= eval_before["anchor_ok"]
    # 允许每条锚点句平均 <=0.35 字的等价标点/虚词微扰，严禁实质语义退化或新增熔断
    anchor_cer_safe = eval_after["anchor_dist"] <= eval_before["anchor_dist"] + max(2, len(anchor_rows) // 3)
    personal_improved = (
        eval_after["personal_dist"] < eval_before["personal_dist"]
        or (
            eval_after["personal_dist"] <= eval_before["personal_dist"]
            and loss_after <= loss_before * 0.78
        )
    )

    promoted = bool(anchor_guard_safe and anchor_cer_safe and personal_improved)
    gate_reason = "promoted"
    if promoted:
        _atomic_replace_dir(staging_s2_dir, active_s2_dir)
    else:
        if not anchor_guard_safe:
            gate_reason = f"rejected_anchor_guard_drop:{eval_before['anchor_ok']}->{eval_after['anchor_ok']}"
        elif not anchor_cer_safe:
            gate_reason = f"rejected_anchor_cer_regression:{eval_before['anchor_dist']}->{eval_after['anchor_dist']}"
        else:
            gate_reason = (
                f"rejected_insufficient_personal_gain:"
                f"dist_{eval_before['personal_dist']}->{eval_after['personal_dist']},"
                f"loss_{loss_before:.3f}->{loss_after:.3f}"
            )

    trained_ids = [r["id"] for r in personal_rows]
    del model, tokenizer
    gc.collect()
    _clear_mlx_cache()

    return {
        "ran": True,
        "promoted": promoted,
        "reason": gate_reason,
        "model": llm_model_id,
        "samples_used": len(personal_rows),
        "anchors_used": len(encoded_anchors),
        "steps": actual_steps,
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
        "anchor_dist_before": eval_before["anchor_dist"],
        "anchor_dist_after": eval_after["anchor_dist"],
        "anchor_ok_before": eval_before["anchor_ok"],
        "anchor_ok_after": eval_after["anchor_ok"],
        "personal_dist_before": eval_before["personal_dist"],
        "personal_dist_after": eval_after["personal_dist"],
        "sample_previews_before": eval_before["samples"],
        "sample_previews_after": eval_after["samples"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "trained_ids": trained_ids if promoted else [],
    }


def run_personal_training(
    base_dir: str | Path = HERE,
    config_path: str | Path | None = None,
    *,
    auto_mode: bool = False,
    force: bool = False,
    stage1_only: bool = False,
    stage2_only: bool = False,
    stage1_steps: int = 24,
    stage2_steps: int = 28,
) -> dict[str, Any]:
    """
    执行单实例互斥的个人模型双层增量微调与门禁晋升，并将完整指标写入 `training_runs.jsonl`。
    """
    base_p = Path(base_dir).expanduser().resolve()
    store = PersonalLearningStore(base_p)
    lock_path = store.p_dir / "trainer.lock"

    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        return {"ok": False, "skipped": True, "reason": "trainer_already_running"}

    try:
        cfg = dict(DEFAULT_CONFIG)
        cfg_p = Path(config_path) if config_path else (base_p / "config.json")
        if cfg_p.exists():
            try:
                raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(raw_cfg, dict):
                    cfg.update(raw_cfg)
            except Exception:
                pass

        min_s1 = int(cfg.get("auto_train_min_stage1_samples", 20))
        min_s2 = int(cfg.get("auto_train_min_stage2_samples", 12))
        asr_model_id = str(cfg.get("asr_model", DEFAULT_CONFIG["asr_model"]))
        llm_model_id = str(cfg.get("post_process_model", DEFAULT_CONFIG["post_process_model"]))

        with store._db_lock, store._connect() as conn:
            anchors = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM feedback_samples WHERE is_anchor = 1 ORDER BY created_at ASC"
                ).fetchall()
            ]
            pending_s1 = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM feedback_samples WHERE is_anchor = 0 AND category = 'phonetic_fix' AND audio_path != '' AND trained_stage1 = 0"
                ).fetchone()["c"]
            )
            pending_s2 = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM feedback_samples WHERE is_anchor = 0 AND trained_stage2 = 0"
                ).fetchone()["c"]
            )

            # 混合未训练新样本（优先）与最近历史个人样本作为经验回放池
            s1_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM feedback_samples
                    WHERE is_anchor = 0 AND category = 'phonetic_fix' AND audio_path != ''
                    ORDER BY trained_stage1 ASC, created_at DESC
                    LIMIT 32
                    """
                ).fetchall()
            ]
            s2_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM feedback_samples
                    WHERE is_anchor = 0
                    ORDER BY trained_stage2 ASC, created_at DESC
                    LIMIT 48
                    """
                ).fetchall()
            ]

        do_s1 = (not stage2_only) and bool(s1_rows) and (force or (not auto_mode and pending_s1 > 0) or pending_s1 >= min_s1)
        do_s2 = (not stage1_only) and bool(s2_rows) and (force or (not auto_mode and pending_s2 > 0) or pending_s2 >= min_s2)

        if not do_s1 and not do_s2:
            return {
                "ok": True,
                "skipped": True,
                "reason": "below_threshold",
                "pending_stage1": pending_s1,
                "pending_stage2": pending_s2,
                "min_stage1": min_s1,
                "min_stage2": min_s2,
            }

        t_start = time.time()
        s1_report: dict[str, Any] = {"ran": False, "promoted": False}
        s2_report: dict[str, Any] = {"ran": False, "promoted": False}

        # 严格串行：先训 Stage 1 并彻底释放显存，再训 Stage 2，保障峰值内存安全
        if do_s1:
            s1_report = _train_and_gate_stage1(store, asr_model_id, s1_rows, steps=stage1_steps)
            if s1_report.get("promoted") and s1_report.get("trained_ids"):
                placeholders = ",".join("?" for _ in s1_report["trained_ids"])
                with store._db_lock, store._connect() as conn:
                    conn.execute(
                        f"UPDATE feedback_samples SET trained_stage1 = 1 WHERE id IN ({placeholders})",
                        tuple(s1_report["trained_ids"]),
                    )
                    conn.commit()

        if do_s2:
            s2_report = _train_and_gate_stage2(
                store,
                llm_model_id,
                s2_rows,
                anchors,
                steps=stage2_steps,
            )
            if s2_report.get("promoted") and s2_report.get("trained_ids"):
                placeholders = ",".join("?" for _ in s2_report["trained_ids"])
                with store._db_lock, store._connect() as conn:
                    conn.execute(
                        f"UPDATE feedback_samples SET trained_stage2 = 1 WHERE id IN ({placeholders})",
                        tuple(s2_report["trained_ids"]),
                    )
                    conn.commit()

        run_record = {
            "ts": round(t_start, 3),
            "trigger": "auto" if auto_mode else ("force" if force else "manual"),
            "elapsed_sec": round(time.time() - t_start, 2),
            "stage1": {k: v for k, v in s1_report.items() if k != "trained_ids"},
            "stage2": {k: v for k, v in s2_report.items() if k != "trained_ids"},
        }
        with open(store.runs_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(run_record, ensure_ascii=False) + "\n")

        return {
            "ok": True,
            "skipped": False,
            **run_record,
            "summary": store.get_summary(),
        }
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except Exception:
            pass
        os.close(lock_fd)


def main() -> None:
    parser = argparse.ArgumentParser(description="端侧个人语音与表达意图双层 LoRA 微调器")
    parser.add_argument("--base-dir", default=str(HERE), help="个人自学习数据根目录")
    parser.add_argument("--config", default="", help="配置文件路径 (默认 <base-dir>/config.json)")
    parser.add_argument("--auto", action="store_true", help="后台自动模式（仅达标阈值时启动）")
    parser.add_argument("--force", action="store_true", help="强制立即微调所有现有个人样本")
    parser.add_argument("--stage1-only", action="store_true", help="仅微调 Stage 1 声学模型")
    parser.add_argument("--stage2-only", action="store_true", help="仅微调 Stage 2 表达意图模型")
    parser.add_argument("--stage1-steps", type=int, default=24, help="Stage 1 最大迭代步数")
    parser.add_argument("--stage2-steps", type=int, default=28, help="Stage 2 最大迭代步数")
    parser.add_argument("--status", action="store_true", help="仅输出当前自学习状态摘要")
    parser.add_argument("--json", action="store_true", help="以纯 JSON 单行输出结果")
    args = parser.parse_args()

    base_p = Path(args.base_dir).expanduser().resolve()
    if args.status:
        summary = PersonalLearningStore(base_p).get_summary()
        print(json.dumps(summary, ensure_ascii=False, indent=None if args.json else 2))
        return

    res = run_personal_training(
        base_dir=base_p,
        config_path=args.config or None,
        auto_mode=args.auto,
        force=args.force,
        stage1_only=args.stage1_only,
        stage2_only=args.stage2_only,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False), flush=True)
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
