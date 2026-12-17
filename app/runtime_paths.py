#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一跨架构路径解析、硬件自适应探测与用户数据迁移底座 (`runtime_paths.py`)

产品品牌: xsser输入法 (`xsser输入法.app` / `com.xsser.inputmethod`)
支持两种运行形态：
1. 独立打包应用态 (`/Applications/xsser输入法.app/Contents/Resources/app/...`)
2. 开发与测试源码态 (`.../qwen-voice-input/app/...`)

不硬编码任何特定用户名或宿主机绝对路径，确保拷到任意 ARM64 / Intel x86_64 Mac 上开箱即用。
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

APP_NAME_CN = "xsser输入法"
APP_BUNDLE_NAME = "xsser输入法.app"
APP_EXECUTABLE_NAME = "XsserInput"
BUNDLE_ID = "com.xsser.inputmethod"
LAUNCHD_LABEL = "com.xsser.inputmethod"
LEGACY_LAUNCHD_LABEL = "com.xsser.voiceinput"
LEGACY_LAUNCHD_LABELS: tuple[str, ...] = ("com.xsser.voiceinput", "com.qwen.voiceinput")

APP_CODE_DIR: Path = Path(__file__).resolve().parent


def _detect_bundle_resources_dir() -> Path | None:
    for env_key in ("XSSER_INPUT_BUNDLE_RESOURCES", "QWEN_VOICE_BUNDLE_RESOURCES"):
        env_res = os.environ.get(env_key, "").strip()
        if env_res:
            p = Path(env_res)
            if p.is_dir():
                return p
    # 标准 .app 结构: <App>.app/Contents/Resources/app/runtime_paths.py
    parent = APP_CODE_DIR.parent
    if parent.name == "Resources" and parent.parent.name == "Contents":
        return parent
    # 开发态构建目录回退: <repo>/build
    dev_build = APP_CODE_DIR.parent / "build"
    if dev_build.is_dir():
        return dev_build
    return None


BUNDLE_RESOURCES_DIR: Path | None = _detect_bundle_resources_dir()


def get_app_bundle_path() -> Path | None:
    if BUNDLE_RESOURCES_DIR is not None and BUNDLE_RESOURCES_DIR.name == "Resources":
        cand = BUNDLE_RESOURCES_DIR.parent.parent
        if cand.suffix == ".app":
            return cand
    sys_app = Path("/Applications") / APP_BUNDLE_NAME
    if sys_app.is_dir():
        return sys_app
    return None


def get_user_data_dir() -> Path:
    for env_key in ("XSSER_INPUT_DATA_DIR", "QWEN_VOICE_DATA_DIR"):
        override = os.environ.get(env_key, "").strip()
        if override:
            p = Path(override).expanduser()
            p.mkdir(parents=True, exist_ok=True)
            return p
    p = Path.home() / "Library" / "Application Support" / "XsserInput"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_user_log_dir() -> Path:
    for env_key in ("XSSER_INPUT_LOG_DIR", "QWEN_VOICE_LOG_DIR"):
        override = os.environ.get(env_key, "").strip()
        if override:
            p = Path(override).expanduser()
            p.mkdir(parents=True, exist_ok=True)
            return p
    p = Path.home() / "Library" / "Logs" / "XsserInput"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_runtime_ipc_dir() -> Path:
    uid = os.getuid()
    p = Path(f"/tmp/xsser-input-{uid}")
    p.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass
    return p


def get_config_path() -> Path:
    return get_user_data_dir() / "config.json"


def get_vocab_path() -> Path:
    return get_user_data_dir() / "vocab.txt"


def get_corrections_path() -> Path:
    return get_user_data_dir() / "corrections.txt"


def get_personalization_dir() -> Path:
    p = get_user_data_dir() / "personalization"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_history_path() -> Path:
    return get_user_data_dir() / "history.jsonl"


def get_lock_file() -> Path:
    return get_runtime_ipc_dir() / "instance.lock"


def get_ipc_command_file() -> Path:
    return get_runtime_ipc_dir() / "ipc_command.json"


def get_log_out_path() -> Path:
    return get_user_log_dir() / "voiceinput.out.log"


def get_log_err_path() -> Path:
    return get_user_log_dir() / "voiceinput.err.log"


def get_launch_agent_plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


def get_physical_ram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return int(out) / (1024.0 ** 3)
    except Exception:
        return 16.0


def get_cpu_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "arm64"
    return "x86_64"


def get_model_search_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key in ("XSSER_INPUT_MODELS_DIR", "QWEN_VOICE_MODELS_DIR"):
        env_m = os.environ.get(env_key, "").strip()
        if env_m:
            p = Path(env_m).expanduser()
            if p.is_dir() and p not in roots:
                roots.append(p)
    if BUNDLE_RESOURCES_DIR is not None:
        bm = BUNDLE_RESOURCES_DIR / "models"
        if bm.is_dir() and bm not in roots:
            roots.append(bm)
    user_m = get_user_data_dir() / "models"
    if user_m not in roots:
        roots.append(user_m)
    return roots


def is_valid_model_asset(cand: Path) -> bool:
    """
    严格校验本地模型文件或目录的完整性，防止未下载完的半截残缺目录被误判为已就绪导致加载崩溃。
    """
    if not cand.exists():
        return False
    if cand.is_file():
        if cand.name.endswith(".part"):
            return False
        if cand.suffix.lower() == ".gguf":
            try:
                if cand.stat().st_size < 50_000_000:
                    return False
                with cand.open("rb") as fh:
                    return fh.read(4) == b"GGUF"
            except OSError:
                return False
        return cand.stat().st_size > 0

    if cand.is_dir():
        if (cand / ".downloading").exists():
            return False
        try:
            # 目录或子目录下存在未转正的 .part 分片说明上次下载未完成
            if any(p.name.endswith(".part") for p in cand.rglob("*.part")):
                return False
        except OSError:
            return False
        # ONNX 模型目录校验
        if (cand / "conv_frontend.onnx").is_file():
            has_enc = (cand / "encoder.int8.onnx").is_file() or (cand / "encoder.onnx").is_file()
            has_dec = (cand / "decoder.int8.onnx").is_file() or (cand / "decoder.onnx").is_file()
            return has_enc and has_dec
        # GGUF 目录校验
        ggufs = [g for g in cand.glob("*.gguf") if g.is_file() and g.stat().st_size >= 50_000_000]
        if ggufs:
            return True
        # MLX / HuggingFace 模型目录校验：必须含 config.json 且至少有 1 个非空 .safetensors 实体文件
        if (cand / "config.json").is_file():
            weights = [
                w for w in cand.glob("*.safetensors")
                if w.exists() and w.stat().st_size >= 1_000_000
            ]
            return len(weights) > 0
    return False


def find_bundled_or_cached_model(rel_subpath: str, hf_repo_id: str | None = None) -> Path | None:
    for root in get_model_search_roots():
        cand = root / rel_subpath
        if is_valid_model_asset(cand):
            return cand

    if hf_repo_id:
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        repo_dir = hf_hub / ("models--" + hf_repo_id.replace("/", "--")) / "snapshots"
        if repo_dir.is_dir():
            snaps = sorted(
                [d for d in repo_dir.iterdir() if d.is_dir()],
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            for snap in snaps:
                if is_valid_model_asset(snap):
                    return snap
    return None


def find_llama_server_binary() -> Path | None:
    arch = get_cpu_arch()
    candidates: list[Path] = []
    if BUNDLE_RESOURCES_DIR is not None:
        candidates.append(BUNDLE_RESOURCES_DIR / "bin" / arch / "llama-server")
        candidates.append(BUNDLE_RESOURCES_DIR / "bin" / "llama-server")
    dev_build = APP_CODE_DIR.parent / "build" / "bin" / arch / "llama-server"
    candidates.append(dev_build)
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    which_p = shutil.which("llama-server")
    return Path(which_p) if which_p else None


DEFAULT_MLX_LLM_MODEL = "mlx-community/Qwen3.5-4B-4bit"
DEFAULT_MLX_LLM_REL_DIR = "mlx/Qwen3.5-4B-4bit"
DEFAULT_GGUF_LLM_MODEL = "gguf/Qwen3.5-4B-Q4_K_M.gguf"
LEGACY_DEFAULT_MLX_LLM_MODELS: frozenset[str] = frozenset({
    "mlx-community/Qwen3-1.7B-4bit",
    "mlx/Qwen3-1.7B-4bit",
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "mlx/Qwen3-4B-Instruct-2507-4bit",
    "mlx-community/Qwen3-8B-4bit",
    "mlx/Qwen3-8B-4bit",
    "mlx-community/Qwen3-14B-4bit",
    "mlx/Qwen3-14B-4bit",
})
LEGACY_DEFAULT_GGUF_LLM_MODELS: frozenset[str] = frozenset({
    "gguf/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
})

SELECTABLE_MLX_LLM_MODELS: tuple[tuple[str, str, str, str], ...] = (
    ("mlx_0_8b", "超轻版 Qwen3.5-0.8B (~0.6 GB)", "mlx-community/Qwen3.5-0.8B-4bit", "mlx/Qwen3.5-0.8B-4bit"),
    ("mlx_2b", "轻量版 Qwen3.5-2B (~1.6 GB)", "mlx-community/Qwen3.5-2B-4bit", "mlx/Qwen3.5-2B-4bit"),
    ("mlx_4b", "极速版 Qwen3.5-4B (~2.8 GB · 推荐默认)", "mlx-community/Qwen3.5-4B-4bit", "mlx/Qwen3.5-4B-4bit"),
    ("mlx_9b", "增强版 Qwen3.5-9B (~5.6 GB)", "mlx-community/Qwen3.5-9B-4bit", "mlx/Qwen3.5-9B-4bit"),
    ("mlx_3_6_27b", "专业版 Qwen3.6-27B (~15.0 GB)", "mlx-community/Qwen3.6-27B-4bit", "mlx/Qwen3.6-27B-4bit"),
    ("mlx_3_8_27b", "旗舰版 Qwen3.8-27B (~15.0 GB · 最新)", "mlx-community/Qwen3.8-27B-4bit", "mlx/Qwen3.8-27B-4bit"),
)


@dataclass
class HardwareProfile:
    arch: str                # "arm64" | "x86_64"
    ram_gb: float
    recommended_backend: str # "mlx" | "onnx_gguf"
    recommended_asr_model: str
    recommended_llm_model: str
    has_27b_mlx: bool


def detect_hardware_profile() -> HardwareProfile:
    arch = get_cpu_arch()
    ram_gb = get_physical_ram_gb()
    p_27b = find_bundled_or_cached_model(
        "mlx/Qwen3.6-27B-4bit",
        hf_repo_id="mlx-community/Qwen3.6-27B-4bit",
    )
    has_27b = p_27b is not None

    if arch == "arm64":
        mlx_asr = find_bundled_or_cached_model(
            "mlx/Qwen3-ASR-1.7B-bf16",
            hf_repo_id="mlx-community/Qwen3-ASR-1.7B-bf16",
        )
        has_mlx_pkg = False
        try:
            import mlx.core  # noqa: F401
            has_mlx_pkg = True
        except Exception:
            has_mlx_pkg = False

        if has_mlx_pkg:
            # Apple Silicon 默认统一推荐 MLX 后端（若模型尚未下载，设置中心支持多源高速一键下载）
            return HardwareProfile(
                arch=arch,
                ram_gb=round(ram_gb, 1),
                recommended_backend="mlx",
                recommended_asr_model="mlx-community/Qwen3-ASR-1.7B-bf16",
                recommended_llm_model=DEFAULT_MLX_LLM_MODEL,
                has_27b_mlx=has_27b,
            )

    return HardwareProfile(
        arch=arch,
        ram_gb=round(ram_gb, 1),
        recommended_backend="onnx_gguf",
        recommended_asr_model="onnx/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        recommended_llm_model=DEFAULT_GGUF_LLM_MODEL,
        has_27b_mlx=has_27b,
    )


def _merge_lines_dedup(target_file: Path, builtin_file: Path, *, is_rule: bool = False) -> None:
    """将内置新增的网络安全专业热词/纠错规则无损并入用户词库（绝不覆盖或丢失用户自建条目）。"""
    if not builtin_file.is_file():
        return
    if not target_file.is_file():
        shutil.copy2(builtin_file, target_file)
        return
    try:
        cur_text = target_file.read_text(encoding="utf-8", errors="replace")
        seen: set[str] = set()
        for raw in cur_text.splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            key = s.split("=>", 1)[0].strip().lower() if (is_rule and "=>" in s) else s.lower()
            if key:
                seen.add(key)

        to_append: list[str] = []
        for raw in builtin_file.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if is_rule and "=>" not in s:
                continue
            key = s.split("=>", 1)[0].strip().lower() if is_rule else s.lower()
            if key and key not in seen:
                seen.add(key)
                to_append.append(s)

        if to_append:
            sep = "" if (not cur_text or cur_text.endswith("\n")) else "\n"
            header = "\n# 内置网络安全与红蓝对抗专业增强词条\n"
            target_file.write_text(
                cur_text + sep + header + "\n".join(to_append) + "\n",
                encoding="utf-8",
            )
    except Exception:
        pass


def ensure_user_data_initialized() -> dict[str, Any]:
    """
    首次启动或版本升级时初始化用户配置目录：
    1. 自动迁移旧版 ~/Library/Application Support/QwenVoiceInput 或 ~/voice-input 的热词表、纠错表与个人学习库；
    2. 自动将内置新增的网络安全专业词库（如 CyberStrike、Pentest 等）无损增量合并进用户词表。
    """
    legacy_candidates = [
        Path.home() / "Library" / "Application Support" / "QwenVoiceInput",
        Path.home() / "voice-input",
    ]

    vocab_dst = get_vocab_path()
    if not vocab_dst.exists():
        for leg in legacy_candidates:
            if (leg / "vocab.txt").is_file():
                shutil.copy2(leg / "vocab.txt", vocab_dst)
                break
    _merge_lines_dedup(vocab_dst, APP_CODE_DIR / "vocab.txt", is_rule=False)

    corr_dst = get_corrections_path()
    if not corr_dst.exists():
        for leg in legacy_candidates:
            if (leg / "corrections.txt").is_file():
                shutil.copy2(leg / "corrections.txt", corr_dst)
                break
    _merge_lines_dedup(corr_dst, APP_CODE_DIR / "corrections.txt", is_rule=True)

    pers_dst = get_personalization_dir()
    if not any(pers_dst.iterdir()):
        for leg in legacy_candidates:
            if (leg / "personalization").is_dir():
                try:
                    shutil.copytree(leg / "personalization", pers_dst, dirs_exist_ok=True)
                    break
                except Exception:
                    pass

    hist_dst = get_history_path()
    if not hist_dst.exists():
        for leg in legacy_candidates:
            if (leg / "history.jsonl").is_file():
                try:
                    shutil.copy2(leg / "history.jsonl", hist_dst)
                    break
                except Exception:
                    pass

    cfg_dst = get_config_path()
    hw = detect_hardware_profile()
    default_cfg: dict[str, Any] = {
        "backend": "auto",  # "auto" | "mlx" | "onnx_gguf"
        "asr_model": hw.recommended_asr_model,
        "post_process_enabled": True,
        "post_process_model": hw.recommended_llm_model,
        "onnx_asr_model": "onnx/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        "gguf_llm_model": DEFAULT_GGUF_LLM_MODEL,
        "hotkey_keycode": 61,
        "hotkey_modifiers": 0,
        "trigger_mode": "hold",
        "hud_enabled": True,
        "streaming_preview_enabled": True,
        "streaming_interval_secs": 0.45,
        "delivery_mode": "after_check",  # "after_check" (默认松开自动AI识别后一次上屏) | "smart_two_phase"
        "delivery_mode_v53_migrated": True,
        "screen_context_discovery_enabled": True,
        "security_domain_bias": True,
        "min_rec_secs": 0.25,
        "hold_tail_pad_secs": 0.10,
        "language": None,  # None=自动中英混输, "zh", "en", "yue", "ja", "ko"
        "max_rec_secs": 60,
        "vocab_file": str(vocab_dst),
        "corrections_file": str(corr_dst),
        "force_simplified_chinese": True,
        "arabic_numerals_enabled": True,
        "dismiss_ime_with_esc": False,
        "beam_size": 3,
        "trie_word_bonus": 0.42,
        "asr_prompt_bias_enabled": False,
        "repetition_penalty": 1.06,
        "audio_preprocess_enabled": True,
        "context_aware_enabled": True,
        "acoustic_rescore_enabled": True,
        "personal_learning_enabled": True,
        "auto_train_idle_secs": 180,
        "auto_train_min_stage2_samples": 12,
        "auto_train_min_stage1_samples": 20,
    }

    if not cfg_dst.exists():
        for leg in legacy_candidates:
            legacy_cfg_path = leg / "config.json"
            if legacy_cfg_path.is_file():
                try:
                    old_raw = json.loads(legacy_cfg_path.read_text(encoding="utf-8"))
                    for k in (
                        "hotkey_keycode",
                        "trigger_mode",
                        "hud_enabled",
                        "language",
                        "max_rec_secs",
                        "force_simplified_chinese",
                        "arabic_numerals_enabled",
                        "dismiss_ime_with_esc",
                    ):
                        if k in old_raw:
                            default_cfg[k] = old_raw[k]
                    break
                except Exception:
                    pass
        cfg_dst.write_text(json.dumps(default_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return default_cfg

    try:
        cur = json.loads(cfg_dst.read_text(encoding="utf-8"))
        if isinstance(cur, dict):
            merged = dict(default_cfg)
            merged.update(cur)
            changed = False
            if str(merged.get("post_process_model", "")).strip() in LEGACY_DEFAULT_MLX_LLM_MODELS:
                merged["post_process_model"] = hw.recommended_llm_model
                changed = True
            if str(merged.get("gguf_llm_model", "")).strip() in LEGACY_DEFAULT_GGUF_LLM_MODELS:
                merged["gguf_llm_model"] = DEFAULT_GGUF_LLM_MODEL
                changed = True
            if not cur.get("delivery_mode_v53_migrated"):
                merged["delivery_mode"] = "after_check"
                merged["delivery_mode_v53_migrated"] = True
                changed = True
            merged["vocab_file"] = str(vocab_dst)
            merged["corrections_file"] = str(corr_dst)
            if changed:
                try:
                    cfg_dst.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                except Exception:
                    pass
            return merged
    except Exception:
        pass
    return default_cfg
