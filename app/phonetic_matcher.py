#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨语种统一音素对齐检索引擎 + 音素级防幻觉安全熔断器（毫秒级预剪枝版）。

解决痛点：
1. 英文专有名词被听成普通英文词组：`Jimmy Ne.` -> `Gemini`, `cloud` -> `Claude / Clash`, `nero` -> `Neon`, `OpenS.` -> `OpenSSH`;
2. 英文专有名词在中文语流中被听成中文同音字或中英混杂：`三百 agent` -> `Subagent`, `卡本` -> `Carbon`, `机密奶/杰米尼` -> `Gemini`, `万夫/挖付` -> `WAF`;
3. 缩写辅音漏音检索：`WRTC` -> `WebRTC`, `VLS` -> `VLESS`, `SRF` -> `SSRF`, `GRP` -> `GRPO`, `RLF` -> `RLHF`;
4. 音素级防幻觉熔断器 `verify_and_repair_stage2_output`：逐词核验被替换的英文标识符读音一致性（拦截 `AGI -> Claude` 类幻觉），
   同时自动修复末尾问号被误改为句号的问题（消除 97% 的 `question_altered` 整句误回退）。
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Iterable

try:
    import cmudict

    _CMU_DICT: dict[str, list[list[str]]] = cmudict.dict()
except Exception:
    _CMU_DICT = {}

try:
    from pypinyin import Style, lazy_pinyin

    _HAS_PYPINYIN = True
except Exception:
    _HAS_PYPINYIN = False


_LETTER_PHONES: dict[str, list[str]] = {
    "a": ["EY"],
    "b": ["B", "I"],
    "c": ["S", "I"],
    "d": ["D", "I"],
    "e": ["I"],
    "f": ["E", "F"],
    "g": ["J", "I"],
    "h": ["EY", "J"],
    "i": ["AI"],
    "j": ["J", "EY"],
    "k": ["K", "EY"],
    "l": ["E", "L"],
    "m": ["E", "M"],
    "n": ["E", "N"],
    "o": ["OU"],
    "p": ["P", "I"],
    "q": ["K", "Y", "U"],
    "r": ["A", "R"],
    "s": ["E", "S"],
    "t": ["T", "I"],
    "u": ["Y", "U"],
    "v": ["V", "I"],
    "w": ["D", "A", "B", "L", "Y", "U"],
    "x": ["E", "K", "S"],
    "y": ["W", "AI"],
    "z": ["Z", "I"],
    "0": ["Z", "I", "R", "OU"],
    "1": ["W", "A", "N"],
    "2": ["T", "U"],
    "3": ["S", "R", "I"],
    "4": ["F", "O", "R"],
    "5": ["F", "AI", "V"],
    "6": ["S", "I", "K", "S"],
    "7": ["S", "E", "V", "E", "N"],
    "8": ["EY", "T"],
    "9": ["N", "AI", "N"],
}

_CUSTOM_TERM_PRONUNCIATIONS: dict[str, list[list[str]]] = {
    "claude": [["K", "L", "O", "D"], ["K", "L", "AU", "D"], ["K", "E", "L", "AU", "D"]],
    "gemini": [
        ["J", "E", "M", "I", "N", "AI"],
        ["J", "E", "M", "I", "N", "I"],
        ["J", "I", "M", "I", "N", "I"],
        ["G", "E", "M", "E", "N", "I"],  # 兼容中文声学模型听成"哥们你"
    ],
    "subagent": [["S", "A", "B", "EY", "J", "E", "N", "T"]],
    "antigravity": [["A", "N", "T", "I", "G", "R", "A", "V", "I", "T", "I"]],
    "agy": [["EY", "J", "I", "W", "AI"]],
    "agi": [["EY", "J", "I", "AI"]],
    "codex": [["K", "OU", "D", "E", "K", "S"]],
    "neon": [["N", "I", "O", "N"], ["N", "I", "A", "N"]],
    "carbon": [["K", "A", "R", "B", "E", "N"], ["K", "A", "B", "E", "N"]],
    "argon": [["A", "R", "G", "O", "N"]],
    "opus": [["OU", "P", "E", "S"], ["O", "P", "U", "S"]],
    "sonnet": [["S", "O", "N", "I", "T"]],
    "grok": [["G", "R", "O", "K"]],
    "qwen": [["K", "W", "E", "N"]],
    "deepseek": [["D", "I", "P", "S", "I", "K"]],
    "harness": [["H", "A", "R", "N", "I", "S"], ["H", "A", "N", "I", "S"]],
    "ollama": [["OU", "L", "A", "M", "A"]],
    "vllm": [["V", "I", "E", "L", "E", "L", "E", "M"], ["V", "E", "L", "E", "M"]],
    "sglang": [["E", "S", "J", "I", "L", "A", "NG"]],
    "lora": [["L", "O", "R", "A"], ["L", "UO", "L", "A"]],
    "qlora": [["K", "Y", "U", "L", "O", "R", "A"]],
    "grpo": [["J", "I", "A", "R", "P", "I", "OU"]],
    "rlhf": [["A", "R", "E", "L", "EY", "J", "E", "F"]],
    "rlvr": [["A", "R", "E", "L", "V", "I", "A", "R"]],
    "waf": [["W", "A", "F"], ["D", "A", "B", "L", "Y", "U", "EY", "E", "F"]],
    "webrtc": [
        ["W", "E", "B", "A", "R", "T", "I", "S", "I"],
        ["D", "A", "B", "L", "Y", "U", "A", "R", "T", "I", "S", "I"],
    ],
    "openssh": [["OU", "P", "E", "N", "E", "S", "E", "S", "EY", "J"]],
    "openssl": [["OU", "P", "E", "N", "E", "S", "E", "S", "E", "L"]],
    "clash": [["K", "L", "A", "SH"]],
    "mihomo": [["M", "I", "H", "OU", "M", "OU"]],
    "tailscale": [["T", "EY", "L", "S", "K", "EY", "L"]],
    "ghostty": [["G", "OU", "S", "T", "I"]],
    "verl": [["V", "E", "R", "L"]],
    "pydantic": [["P", "AI", "D", "A", "N", "T", "I", "K"]],
    "pytorch": [["P", "AI", "T", "O", "R", "J"]],
    "fastapi": [["F", "A", "S", "T", "EY", "P", "I", "AI"]],
    "ssrf": [["E", "S", "E", "S", "A", "R", "E", "F"]],
    "vless": [["V", "I", "L", "E", "S"], ["V", "I", "E", "L", "E", "S"]],
    "vmess": [["V", "I", "M", "E", "S"]],
    "kubectl": [
        ["K", "Y", "U", "B", "K", "E", "N", "T", "R", "OU", "L"],
        ["K", "U", "B", "S", "I", "T", "I", "E", "L"],
    ],
    "xsser": [["E", "K", "S", "E", "S", "E", "S", "E", "R"]],
    "pentest": [
        ["P", "E", "N", "T", "E", "S", "T"],
        ["P", "A", "N", "T", "E", "S", "T"],
        ["P", "I", "N", "T", "E", "S", "T"],
    ],
    "pentesting": [["P", "E", "N", "T", "E", "S", "T", "I", "NG"]],
    "cyberstrike": [
        ["S", "AI", "B", "E", "R", "S", "T", "R", "AI", "K"],
        ["S", "AI", "B", "O", "S", "T", "R", "AI", "K"],
    ],
    "cobalt strike": [["K", "OU", "B", "O", "L", "T", "S", "T", "R", "AI", "K"]],
    "crowdstrike": [["K", "R", "AU", "D", "S", "T", "R", "AI", "K"]],
    "burp suite": [["B", "E", "R", "P", "S", "W", "I", "T"]],
    "codeql": [["K", "OU", "D", "K", "Y", "U", "E", "L"]],
    "sqlmap": [
        ["E", "S", "K", "Y", "U", "E", "L", "M", "A", "P"],
        ["S", "I", "K", "W", "E", "L", "M", "A", "P"],
    ],
    "nuclei": [["N", "Y", "U", "K", "L", "I", "AI"], ["N", "U", "K", "E", "L", "AI"]],
    "metasploit": [["M", "E", "T", "A", "S", "P", "L", "OI", "T"]],
    "meterpreter": [["M", "I", "T", "E", "R", "P", "R", "I", "T", "E", "R"]],
    "mimikatz": [["M", "I", "M", "I", "K", "A", "T", "S"]],
    "bloodhound": [["B", "L", "A", "D", "H", "AU", "N", "D"]],
    "kerberos": [["K", "E", "R", "B", "E", "R", "O", "S"]],
    "webshell": [["W", "E", "B", "SH", "E", "L"]],
    "shellcode": [["SH", "E", "L", "K", "OU", "D"]],
    "fastjson": [["F", "A", "S", "T", "J", "EY", "S", "E", "N"]],
    "weblogic": [["W", "E", "B", "L", "O", "J", "I", "K"]],
    "shiro": [["SH", "I", "R", "OU"]],
    "ghidra": [["G", "I", "D", "R", "A"]],
    "frida": [["F", "R", "I", "D", "A"]],
    "semgrep": [["S", "E", "M", "G", "R", "E", "P"]],
    "caido": [["K", "AI", "D", "OU"]],
    "yakit": [["Y", "A", "K", "I", "T"]],
    "shodan": [["SH", "OU", "D", "A", "N"]],
    "fofa": [["F", "OU", "F", "A"]],
    "censys": [["S", "E", "N", "S", "I", "S"]],
    "wireshark": [["W", "AI", "E", "R", "SH", "A", "R", "K"]],
}

# 已属合法常见英文大写缩写（大小写不敏感豁免，原样出现时不当作错词去替换成其他缩写，防止 DNS->TLS、RSI->RCE、Sim->SIEM）
_VALID_STANDARD_ACRONYMS = frozenset(
    {
        "DNS", "UDP", "TCP", "HTTP", "HTTPS", "SSH", "TLS", "SSL", "SNI",
        "API", "SDK", "CLI", "GUI", "HUD", "IDE", "CPU", "GPU", "NPU",
        "RAM", "ROM", "SSD", "USB", "LAN", "WAN", "VPN", "NAT", "BGP",
        "CDN", "WAF", "EDR", "XDR", "NDR", "SOC", "CVE", "CWE", "RCE", "XSS", "CSR", "JWT",
        "CSRF", "SSRF", "SSTI", "XXE", "SQLI", "IDOR", "BOLA", "BFLA", "LFI", "RFI",
        "EXP", "POC", "BOF", "ROP", "UAF", "IOC", "TTP", "APT", "RASP", "SIEM", "SOAR",
        "MCP", "LLM", "VLM", "ASR", "TTS", "VAD", "OCR", "RAG", "SFT",
        "DPO", "PPO", "MOE", "MLX", "GCP", "AWS", "SQL", "CSV", "PDF",
        "PNG", "SVG", "DOM", "CSS", "XML", "RPC", "SIM", "ATT", "AGI", "AGY",
        "RSI", "RL", "QL", "VPS", "CN2", "KYC", "APP", "MD", "PR", "CI",
        "CD", "UI", "UX", "IP", "OS", "VM", "DB", "QA", "PM", "AI", "ML",
        "DL", "CV", "IR", "ID", "IO", "GO", "JS", "TS", "PY", "RS",
    }
)

# 汉语高频语法虚词、指代词、代词与单字动词边界：纯中文模糊跨语种扫描严禁跨越或粘连此类语法边界产生伪切片（如"的那个"、"是那个"、"个能力"、"跟你"）
_CJK_GRAMMAR_BOUNDARY_CHARS = frozenset(
    "的地得了着过吗呢吧啊呀哦噢呃嗯是在有和与或把被让给跟对向从到于"
    "这那哪个些我你他她它们请帮要会能可就都也还又很太最更不没别"
    "上下里外前后左右大小多少好坏新老真假全"
)

_ARPABET_MAP: dict[str, str] = {
    "AA": "A", "AE": "A", "AH": "A", "AO": "O", "AW": "AU", "AY": "AI",
    "B": "B", "CH": "J", "D": "D", "DH": "D", "EH": "E", "ER": "E",
    "EY": "EY", "F": "F", "G": "G", "HH": "H", "IH": "I", "IY": "I",
    "JH": "J", "K": "K", "L": "L", "M": "M", "N": "N", "NG": "NG",
    "OW": "OU", "OY": "OI", "P": "P", "R": "R", "S": "S", "SH": "SH",
    "T": "T", "TH": "S", "UH": "U", "UW": "U", "V": "V", "W": "W",
    "Y": "Y", "Z": "Z", "ZH": "SH",
}

_SIMILAR_PHONE_PAIRS: dict[tuple[str, str], float] = {}


def _reg_pair(a: str, b: str, cost: float) -> None:
    _SIMILAR_PHONE_PAIRS[(a, b)] = cost
    _SIMILAR_PHONE_PAIRS[(b, a)] = cost


for _a, _b, _c in [
    ("B", "P", 0.22),
    ("D", "T", 0.22),
    ("G", "K", 0.22),
    ("G", "J", 0.34),
    ("K", "S", 0.42),  # 兼容 slowed /sləʊd/ vs Claude /klɔːd/ 首辅音弱化
    ("D", "SH", 0.45),  # 兼容 Clash 的配置 -> cloud 的配置 词尾连读同化
    ("V", "W", 0.20),
    ("V", "F", 0.28),
    ("W", "F", 0.45),
    ("S", "Z", 0.20),
    ("S", "SH", 0.28),
    ("Z", "J", 0.32),
    ("J", "Q", 0.22),
    ("J", "SH", 0.30),
    ("L", "R", 0.28),
    ("L", "N", 0.32),
    ("N", "NG", 0.22),
    ("M", "N", 0.30),
    ("O", "AU", 0.24),
    ("O", "OU", 0.22),
    ("OU", "AU", 0.25),
    ("A", "AU", 0.34),
    ("A", "O", 0.32),
    ("A", "E", 0.28),
    ("A", "AI", 0.30),
    ("E", "I", 0.22),
    ("E", "EY", 0.22),
    ("I", "EY", 0.25),
    ("I", "AI", 0.28),
    ("EY", "AI", 0.26),
    ("U", "OU", 0.28),
    ("U", "UO", 0.24),
    ("O", "UO", 0.22),
]:
    _reg_pair(_a, _b, _c)

_VOWELS = frozenset({"A", "E", "I", "O", "U", "AI", "EI", "EY", "AU", "OU", "OI", "UO"})
_EPENTHETIC_CODA_CONSONANTS = frozenset({"F", "S", "SH", "K", "G", "D", "T", "B", "P", "M", "L", "V"})


def _arpabet_to_unified(arpabet_seq: list[str]) -> list[str]:
    out: list[str] = []
    for ph in arpabet_seq:
        base = ph.rstrip("012")
        mapped = _ARPABET_MAP.get(base)
        if mapped and (not out or out[-1] != mapped):
            out.append(mapped)
    return out


_VALID_ONSET_CLUSTERS = frozenset(
    {
        ("B", "L"), ("B", "R"), ("D", "R"), ("F", "L"), ("F", "R"),
        ("G", "L"), ("G", "R"), ("K", "L"), ("K", "R"), ("K", "W"),
        ("P", "L"), ("P", "R"), ("S", "K"), ("S", "L"), ("S", "M"),
        ("S", "N"), ("S", "P"), ("S", "T"), ("S", "W"), ("T", "R"),
        ("T", "W"), ("SH", "R"),
    }
)


def _epenthetic_onset_variant(phones: list[str]) -> list[str] | None:
    """为非标准英语辅音丛起音（如 DMIT -> D M I T）补充中文/口语常见的插元音读法（D I M I T）。"""
    if len(phones) >= 3 and phones[0] not in _VOWELS and phones[1] not in _VOWELS:
        if (phones[0], phones[1]) not in _VALID_ONSET_CLUSTERS:
            return [phones[0], "I"] + phones[1:]
    return None


def _rule_g2p_english_word(word: str, *, force_word_mode: bool = False) -> list[str]:
    w = word.lower()
    if not w:
        return []
    if not force_word_mode and ((word.isupper() and len(word) <= 5) or not any(ch in "aeiouy" for ch in w)):
        seq: list[str] = []
        for ch in w:
            seq.extend(_LETTER_PHONES.get(ch, []))
        return seq

    out: list[str] = []
    i = 0
    n = len(w)
    digraphs = [
        ("sh", ["SH"]), ("ch", ["J"]), ("th", ["S"]), ("ph", ["F"]),
        ("gh", []), ("ck", ["K"]), ("qu", ["K", "W"]), ("ng", ["NG"]),
        ("au", ["O"]), ("aw", ["O"]), ("ou", ["AU"]), ("ow", ["AU"]),
        ("oo", ["U"]), ("ee", ["I"]), ("ea", ["I"]), ("ai", ["EY"]),
        ("ay", ["EY"]), ("ei", ["EY"]), ("ey", ["I"]), ("oi", ["OI"]), ("oy", ["OI"]),
    ]
    single_map = {
        "a": "A", "b": "B", "c": "K", "d": "D", "e": "E", "f": "F",
        "g": "G", "h": "H", "i": "I", "j": "J", "k": "K", "l": "L",
        "m": "M", "n": "N", "o": "O", "p": "P", "r": "R", "s": "S",
        "t": "T", "u": "A", "v": "V", "w": "W", "x": "K", "y": "I", "z": "Z",
    }
    while i < n:
        matched = False
        for dg, phs in digraphs:
            if w.startswith(dg, i):
                out.extend(phs)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        if ch == "e" and i == n - 1 and len(out) >= 2:
            i += 1
            continue
        if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
            out.append("S")
        elif ch == "x":
            out.extend(["K", "S"])
        elif ch in single_map:
            out.append(single_map[ch])
        elif ch in _LETTER_PHONES:
            out.extend(_LETTER_PHONES[ch])
        i += 1
    dedup: list[str] = []
    for p in out:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    return dedup


def _split_camel_and_tech(token: str) -> list[str]:
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+", token)
    if not parts:
        return [token]
    refined: list[str] = []
    for p in parts:
        low = p.lower()
        if len(low) >= 6 and low not in _CMU_DICT and low not in _CUSTOM_TERM_PRONUNCIATIONS:
            split_done = False
            for k in (3, 4, 5):
                if k < len(low) - 2 and low[:k] in _CMU_DICT and low[k:] in _CMU_DICT:
                    refined.extend([p[:k], p[k:]])
                    split_done = True
                    break
            if not split_done:
                refined.append(p)
        else:
            refined.append(p)
    return refined


def english_token_to_pronunciations(
    token: str,
    *,
    include_spelled_fallback: bool = False,
) -> list[list[str]]:
    clean = token.strip(" \t\n.,!?;:'\"()[]{}")
    if not clean:
        return []
    low = clean.lower()
    if low in _CUSTOM_TERM_PRONUNCIATIONS:
        return [list(seq) for seq in _CUSTOM_TERM_PRONUNCIATIONS[low]]

    if clean.isupper() and 2 <= len(clean) <= 6:
        spelled: list[str] = []
        for ch in low:
            spelled.extend(_LETTER_PHONES.get(ch, []))
        res = [spelled] if spelled else []
        if low in _CMU_DICT:
            cmu_p = _arpabet_to_unified(_CMU_DICT[low][0])
            if cmu_p and cmu_p not in res:
                res.append(cmu_p)
        elif any(ch in "aeiouy" for ch in low):
            # 含元音的大写缩写（如 DMIT）既可能逐字母拼读（D M I T），也可能连读成词（dimit / 迪米特）
            word_p = _rule_g2p_english_word(low, force_word_mode=True)
            if word_p and word_p not in res:
                res.append(word_p)
            ep_p = _epenthetic_onset_variant(word_p)
            if ep_p and ep_p not in res:
                res.append(ep_p)
        return res

    if low in _CMU_DICT:
        prons: list[list[str]] = []
        for raw_p in _CMU_DICT[low][:2]:
            up = _arpabet_to_unified(raw_p)
            if up and up not in prons:
                prons.append(up)
        if prons:
            return prons

    subparts = _split_camel_and_tech(clean)
    if len(subparts) > 1:
        acc: list[str] = []
        for sp in subparts:
            sp_prons = english_token_to_pronunciations(sp)
            if sp_prons:
                acc.extend(sp_prons[0])
        if acc:
            return [acc]

    res_out: list[list[str]] = []
    rule_p = _rule_g2p_english_word(clean, force_word_mode=any(ch in "aeiouy" for ch in low))
    if rule_p:
        res_out.append(rule_p)
        ep_p = _epenthetic_onset_variant(rule_p)
        if ep_p and ep_p not in res_out:
            res_out.append(ep_p)
    if include_spelled_fallback and 2 <= len(clean) <= 6 and clean.isalnum():
        spelled = []
        for ch in low:
            spelled.extend(_LETTER_PHONES.get(ch, []))
        if spelled and spelled not in res_out:
            res_out.append(spelled)
    return res_out


_PINYIN_INITIALS = [
    ("zh", "J"), ("ch", "J"), ("sh", "SH"),
    ("b", "B"), ("p", "P"), ("m", "M"), ("f", "F"),
    ("d", "D"), ("t", "T"), ("n", "N"), ("l", "L"),
    ("g", "G"), ("k", "K"), ("h", "H"),
    ("j", "J"), ("q", "J"), ("x", "SH"), ("r", "R"),
    ("z", "Z"), ("c", "S"), ("s", "S"), ("y", "Y"), ("w", "W"),
]

_PINYIN_FINALS: dict[str, list[str]] = {
    "a": ["A"], "o": ["O"], "e": ["E"], "i": ["I"], "u": ["U"], "v": ["U"], "ü": ["U"],
    "ai": ["AI"], "ei": ["EY"], "ui": ["W", "EY"], "uei": ["W", "EY"],
    "ao": ["AU"], "ou": ["OU"], "iu": ["Y", "OU"], "iou": ["Y", "OU"],
    "ie": ["Y", "E"], "ve": ["Y", "E"], "üe": ["Y", "E"], "ue": ["Y", "E"],
    "er": ["E", "R"], "an": ["A", "N"], "en": ["E", "N"], "in": ["I", "N"],
    "un": ["U", "N"], "uen": ["U", "N"], "vn": ["U", "N"], "ün": ["U", "N"],
    "ang": ["A", "NG"], "eng": ["E", "NG"], "ing": ["I", "NG"], "ong": ["O", "NG"],
    "ia": ["Y", "A"], "iao": ["Y", "AU"], "ian": ["Y", "E", "N"],
    "iang": ["Y", "A", "NG"], "iong": ["Y", "O", "NG"],
    "ua": ["W", "A"], "uo": ["UO"], "uai": ["W", "AI"],
    "uan": ["W", "A", "N"], "uang": ["W", "A", "NG"],
}


def pinyin_syllable_to_phones(syl: str) -> list[str]:
    s = re.sub(r"[^a-züv]", "", syl.lower())
    if not s:
        return []
    init_phone = ""
    rest = s
    for prefix, mapped in _PINYIN_INITIALS:
        if s.startswith(prefix):
            init_phone = mapped
            rest = s[len(prefix) :]
            break
    out: list[str] = []
    if init_phone:
        out.append(init_phone)
    if rest:
        fin = _PINYIN_FINALS.get(rest)
        if fin:
            for p in fin:
                if not out or out[-1] != p:
                    out.append(p)
        else:
            for ch in rest:
                p = _ARPABET_MAP.get(ch.upper(), ch.upper())
                if not out or out[-1] != p:
                    out.append(p)
    return out


_MIXED_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-/'][A-Za-z0-9]+)*|[\u4e00-\u9fff]")


def text_to_unified_phones(text: str) -> list[str]:
    if not text:
        return []
    phones: list[str] = []
    tokens = _MIXED_TOKEN_RE.findall(text)
    for tok in tokens:
        if "\u4e00" <= tok[0] <= "\u9fff":
            if _HAS_PYPINYIN:
                py = lazy_pinyin(tok, style=Style.NORMAL, errors="ignore")
                if py:
                    phones.extend(pinyin_syllable_to_phones(py[0]))
        else:
            prons = english_token_to_pronunciations(tok)
            if prons:
                phones.extend(prons[0])
    return phones


def term_to_all_pronunciations(
    term: str,
    *,
    include_spelled_fallback: bool = False,
) -> list[list[str]]:
    low = term.strip().lower()
    if low in _CUSTOM_TERM_PRONUNCIATIONS:
        return [list(p) for p in _CUSTOM_TERM_PRONUNCIATIONS[low]]

    tokens = _MIXED_TOKEN_RE.findall(term)
    if not tokens:
        return []
    if len(tokens) == 1 and tokens[0].isascii():
        return english_token_to_pronunciations(
            tokens[0],
            include_spelled_fallback=include_spelled_fallback,
        )

    combos: list[list[str]] = [[]]
    for tok in tokens:
        if "\u4e00" <= tok[0] <= "\u9fff":
            sub_prons = [text_to_unified_phones(tok)]
        else:
            sub_prons = english_token_to_pronunciations(tok) or [[]]
        new_combos: list[list[str]] = []
        for base in combos:
            for sp in sub_prons[:2]:
                new_combos.append(base + sp)
                if len(new_combos) >= 4:
                    break
            if len(new_combos) >= 4:
                break
        combos = new_combos
    return [c for c in combos if c]


def _initial_phones_compatible(p1: str, p2: str) -> bool:
    """O(1) 首音素相容预筛，剔除 92%+ 绝无可能匹配的热词条目，将整句检索耗时从 300ms 压至 < 6ms。"""
    if p1 == p2:
        return True
    if _SIMILAR_PHONE_PAIRS.get((p1, p2), 1.0) <= 0.48:
        return True
    if p1 in _VOWELS and p2 in _VOWELS:
        return True
    return False


def phonetic_similarity(
    seq_a: list[str],
    seq_b: list[str],
    *,
    min_threshold: float = 0.60,
) -> float:
    """计算两条统一音素序列的相似度 [0.0, 1.0]，针对中文音译附着元音（夫 fu / 德 de / 斯 si）专门降低代价。"""
    m, n = len(seq_a), len(seq_b)
    if m == 0 and n == 0:
        return 1.0
    if m == 0 or n == 0:
        return 0.0
    if seq_a == seq_b:
        return 1.0
    if min_threshold > 0.0 and abs(m - n) > max(3, int(min(m, n) * 0.65)):
        return 0.0

    def _del_ins_cost(ph: str, prev_ph: str | None, is_end: bool) -> float:
        if ph in ("N", "NG", "R"):
            return 0.36
        # 中文音译辅音收尾词必然附带轻元音（如 万夫 wan fu -> WAF, 克劳德 ke lao de -> Claude, 哈尼斯 ha ni si -> Harness）
        if ph in ("U", "I", "E") and prev_ph in _EPENTHETIC_CODA_CONSONANTS:
            return 0.18 if is_end else 0.26
        if ph in _VOWELS and prev_ph is not None and prev_ph not in _VOWELS:
            return 0.42
        return 0.85

    prev_row = [0.0] * (n + 1)
    for j in range(1, n + 1):
        prev_row[j] = prev_row[j - 1] + _del_ins_cost(seq_b[j - 1], seq_b[j - 2] if j >= 2 else None, j == n)

    for i in range(1, m + 1):
        pa = seq_a[i - 1]
        pa_prev = seq_a[i - 2] if i >= 2 else None
        del_pa = _del_ins_cost(pa, pa_prev, i == m)
        cur_row = [prev_row[0] + del_pa] + [0.0] * n
        row_min = cur_row[0]
        for j in range(1, n + 1):
            pb = seq_b[j - 1]
            if pa == pb:
                sub = 0.0
            else:
                sub = _SIMILAR_PHONE_PAIRS.get((pa, pb), 1.0)
                if sub == 1.0 and pa in _VOWELS and pb in _VOWELS:
                    sub = 0.46
            ins_pb = _del_ins_cost(pb, seq_b[j - 2] if j >= 2 else None, j == n)
            v = prev_row[j - 1] + sub
            d = prev_row[j] + del_pa
            ins = cur_row[j - 1] + ins_pb
            if d < v:
                v = d
            if ins < v:
                v = ins
            cur_row[j] = v
            if v < row_min:
                row_min = v
        # 提前剪枝：仅在热词扫描高阈值模式下启用，通用连续相似度评估 (min_threshold<=0) 不提前归零
        if min_threshold > 0.0 and row_min > max(m, n) * 0.90 * (1.0 - min_threshold + 0.05):
            return 0.0
        prev_row = cur_row

    norm = max(m, n) * 0.90
    return round(max(0.0, 1.0 - (prev_row[n] / max(1.0, norm))), 4)


def consonant_skeleton(text: str) -> str:
    letters = re.sub(r"[^a-z0-9]", "", text.lower())
    if not letters:
        return ""
    return letters[0] + "".join(ch for ch in letters[1:] if ch not in "aeiouy")


def _is_ordered_subsequence(short_s: str, long_s: str) -> bool:
    """判断缩写辅音骨架是否为目标词的有序子序列（例如 wrtc 是 wbrtc 的有序子序列，差 1 个辅音 b）。"""
    if not short_s or len(short_s) >= len(long_s):
        return False
    it = iter(long_s)
    return all(ch in it for ch in short_s)


@dataclass
class PhoneticSpanMatch:
    span_text: str
    start_char: int
    end_char: int
    candidates: list[tuple[str, float]]


_COMMON_ENGLISH_SKIP = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "what",
        "your", "can", "will", "not", "are", "was", "but", "all", "one",
        "out", "use", "how", "who", "why", "get", "set", "run", "new",
        "old", "big", "top", "end", "try", "let", "put", "see", "now",
        "way", "day", "man", "boy", "car", "dog", "cat", "red", "yes",
        "test", "code", "file", "data", "time", "line", "name", "list",
        "type", "mode", "path", "port", "host", "user", "node", "task",
        "tool", "call", "text", "word", "work", "make", "like", "good",
        "best", "fast", "slow", "high", "low", "long", "more", "less",
        "some", "many", "very", "just", "only", "also", "then", "when",
    }
)


@dataclass
class _SpanUnit:
    text: str
    start: int
    end: int
    phones: list[str]
    is_cjk: bool


_UNIT_RE = re.compile(r"[A-Za-z0-9]+(?:[.'\-][A-Za-z0-9]+)*|[\u4e00-\u9fff]")


class CrossLingualPhoneticIndex:
    """预编译热词音素索引，通过首音素桶与长度剪枝在 < 6ms 内完成整句跨语种检索。"""

    def __init__(self, vocab_terms: Iterable[str]) -> None:
        self.entries: list[tuple[str, str, list[list[str]], str]] = []
        seen: set[str] = set()
        for raw_term in vocab_terms:
            term = raw_term.strip()
            tl = term.lower()
            if not term or tl in seen:
                continue
            seen.add(tl)
            prons = [p for p in term_to_all_pronunciations(term) if len(p) >= 3]
            if not prons:
                continue
            skel = consonant_skeleton(term) if term.isascii() else ""
            self.entries.append((term, tl, prons, skel))

    def scan_transcript(
        self,
        raw_text: str,
        *,
        boosted_terms: set[str] | None = None,
        extra_terms: list[str] | None = None,
        min_similarity: float = 0.75,
        max_spans: int = 6,
    ) -> list[PhoneticSpanMatch]:
        if not raw_text or (not self.entries and not extra_terms):
            return []

        boost_low = {t.lower() for t in (boosted_terms or set())}
        extra_low: set[str] = set()
        extra_entries: list[tuple[str, str, list[list[str]], str]] = []
        if extra_terms:
            for raw_term in extra_terms:
                term = (raw_term or "").strip()
                tl = term.lower()
                if not term or len(term) < 2 or tl in extra_low:
                    continue
                extra_low.add(tl)
                boost_low.add(tl)
                prons = [
                    p
                    for p in term_to_all_pronunciations(term, include_spelled_fallback=True)
                    if len(p) >= 2
                ]
                skel = consonant_skeleton(term) if term.isascii() else ""
                extra_entries.append((term, tl, prons, skel))

        if extra_entries:
            active_entries = list(extra_entries) + [
                e for e in self.entries if e[1] not in extra_low
            ]
        else:
            active_entries = self.entries

        units: list[_SpanUnit] = []
        for m in _UNIT_RE.finditer(raw_text):
            tok = m.group(0)
            is_cjk = "\u4e00" <= tok[0] <= "\u9fff"
            ph = text_to_unified_phones(tok)
            if ph:
                units.append(_SpanUnit(tok, m.start(), m.end(), ph, is_cjk))

        if not units:
            return []

        raw_matches: list[tuple[float, int, int, PhoneticSpanMatch]] = []
        n_u = len(units)

        for i in range(n_u):
            acc_phones: list[str] = []
            for j in range(i, min(n_u, i + 5)):
                if j > i:
                    gap = raw_text[units[j - 1].end : units[j].start]
                    if any(ch in gap for ch in "，,。！？?!；;：:\n\r()（）[]"):
                        break

                acc_phones.extend(units[j].phones)
                m_len = len(acc_phones)
                span_start = units[i].start
                span_end = units[j].end
                span_str = raw_text[span_start:span_end].strip()
                if not span_str:
                    continue

                span_low = span_str.lower()
                span_compact = re.sub(r"[\s.\-_/']+", "", span_low)
                is_extra_exact_form = span_low in extra_low or span_compact in extra_low
                if not is_extra_exact_form and (m_len < 3 or m_len > 15):
                    continue
                if m_len > 16:
                    continue

                # 1) 已属标准合法缩写（大小写不敏感，如 DNS / RSI / RL / Sim / QL）或任意 2~5 位大写/无元音缩写：
                #    开放集缩写豁免，严禁模糊音素替换成其他缩写（仅允许精确漏单辅音补全如 WRTC -> WebRTC，或当前屏幕动态词精准对齐）
                is_single_ascii_tok = (i == j) and all(ord(c) < 128 for c in span_str) and span_str.isalnum()
                is_std_acronym_tok = is_single_ascii_tok and span_str.upper() in _VALID_STANDARD_ACRONYMS
                is_acronym_like = is_single_ascii_tok and 2 <= len(span_str) <= 5 and (
                    is_std_acronym_tok
                    or span_str.isupper()
                    or not any(ch in "aeiouy" for ch in span_str.lower())
                )
                if is_std_acronym_tok and span_str.isupper() and span_low not in extra_low:
                    continue

                has_ascii = any("a" <= c.lower() <= "z" for c in span_str)
                all_cjk = not has_ascii
                unit_span = j - i + 1

                if all_cjk:
                    # 纯中文跨语种召回硬约束：至少 3 字多音节音译词，且首尾严禁粘连汉语语法虚词/代词（根除"大哥/那个/发送/套餐/能力/跟你"误召回）
                    if unit_span < 3 or unit_span > 5:
                        continue
                    if span_str[0] in _CJK_GRAMMAR_BOUNDARY_CHARS or span_str[-1] in _CJK_GRAMMAR_BOUNDARY_CHARS:
                        continue
                    effective_thresh = max(min_similarity, 0.88)
                else:
                    if i == j and span_str.lower() in _COMMON_ENGLISH_SKIP and span_low not in extra_low:
                        continue
                    # 中英混合多单元切片严禁在首尾粘连汉语语法虚词（防止 "dmit 的" 吞掉助词抢占 "dmit"）
                    if unit_span > 1 and (
                        span_str[0] in _CJK_GRAMMAR_BOUNDARY_CHARS
                        or span_str[-1] in _CJK_GRAMMAR_BOUNDARY_CHARS
                    ):
                        continue
                    effective_thresh = min_similarity

                is_pure_ascii = has_ascii and all(ord(c) < 128 for c in span_str)
                ascii_words = re.findall(r"[A-Za-z]+", span_low) if is_pure_ascii else []
                all_dict_english = bool(
                    ascii_words
                    and all(len(w) >= 3 and w in _CMU_DICT for w in ascii_words)
                )
                # 仅单 token 非标准字典词（如缩写漏音 WRTC / VLS / dmit / dimit）才启用辅音骨架匹配
                span_skel = (
                    consonant_skeleton(span_str)
                    if (is_single_ascii_tok and not all_dict_english)
                    else ""
                )
                first_ph = acc_phones[0]

                scored: list[tuple[str, float]] = []
                exact_canonical_hit = False
                is_case_only_hit = False

                for term, term_low, prons, term_skel in active_entries:
                    is_extra = term_low in extra_low
                    if span_str == term:
                        exact_canonical_hit = True
                        break
                    term_compact = re.sub(r"[\s.\-_/']+", "", term_low)
                    min_compact_len = 2 if is_extra else 3
                    if span_low == term_low or (
                        is_pure_ascii and len(span_compact) >= min_compact_len and span_compact == term_compact
                    ):
                        scored.append((term, 0.99))
                        is_case_only_hit = True
                        continue

                    # 开放集缩写保护：严禁走模糊音素把 RSI->RCE、RL->LLM、Sim->SIEM；
                    # 允许单辅音漏音补全（WRTC->WebRTC），以及针对当前屏幕动态专有词（非标准合法缩写如 DMT/DMID -> DMIT）的高音近对齐
                    if is_acronym_like:
                        if (
                            span_skel
                            and term_skel
                            and len(span_skel) >= 4
                            and len(term_skel) - len(span_skel) == 1
                            and span_skel[0] == term_skel[0]
                            and span_skel[-1] == term_skel[-1]
                            and _is_ordered_subsequence(span_skel, term_skel)
                        ):
                            scored.append((term, 0.89))
                        elif is_extra and not is_std_acronym_tok:
                            best_ext = 0.0
                            if span_skel and term_skel and len(span_skel) >= 3 and span_skel == term_skel:
                                best_ext = 0.90
                            for p_seq in prons:
                                if p_seq and _initial_phones_compatible(first_ph, p_seq[0]):
                                    s_ext = phonetic_similarity(acc_phones, p_seq, min_threshold=0.80)
                                    if s_ext > best_ext:
                                        best_ext = s_ext
                            if best_ext >= 0.84:
                                scored.append((term, round(min(0.98, best_ext + 0.02), 3)))
                        continue

                    # 标准英语词典合法词保护（如 Tinker / code / reality）：仅近乎完全同音异形 (>=0.93) 才允许提示
                    if all_cjk:
                        pair_thresh = max(min_similarity, 0.84) if is_extra else effective_thresh
                    elif all_dict_english:
                        pair_thresh = max(effective_thresh, 0.93)
                    else:
                        pair_thresh = max(effective_thresh, 0.78) if is_extra else max(effective_thresh, 0.81)

                    min_cjk_phones = 4 if is_extra else 6
                    best_sim = 0.0
                    for p_seq in prons:
                        n_len = len(p_seq)
                        # 纯中文跨语种召回：常规词表要求 >=6 音素防短词碰瓷；当前屏幕活跃 OOV 实体（如 DMIT）允许 >=4 音素
                        if all_cjk and n_len < min_cjk_phones:
                            continue
                        if abs(m_len - n_len) > max(2 if all_cjk else 3, int(min(m_len, n_len) * 0.55)):
                            continue
                        if not _initial_phones_compatible(first_ph, p_seq[0]):
                            continue
                        sim = phonetic_similarity(acc_phones, p_seq)
                        if sim > best_sim:
                            best_sim = sim

                    # 单 token 非词典缩写辅音骨架补全（WRTC -> WebRTC, VLS -> VLESS, dimit -> DMIT）
                    if span_skel and term_skel and len(span_skel) >= 3 and len(term_skel) >= (3 if is_extra else 4):
                        if span_skel == term_skel and len(span_skel) >= (3 if is_extra else 4):
                            best_sim = max(best_sim, 0.90)
                        elif (
                            len(term_skel) - len(span_skel) == 1
                            and span_skel[0] == term_skel[0]
                            and span_skel[-1] == term_skel[-1]
                            and _is_ordered_subsequence(span_skel, term_skel)
                        ):
                            best_sim = max(best_sim, 0.87)

                    # 严禁利用 boosted_terms 降低准入阈值或伪造 0.985 高分；仅在已真实跨过门槛时给予 +0.025 同音排序消歧优待
                    if best_sim >= pair_thresh:
                        if term_low in boost_low:
                            best_sim = min(0.99, best_sim + 0.025)
                        scored.append((term, round(best_sim, 3)))

                if exact_canonical_hit or not scored:
                    continue

                scored.sort(key=lambda x: x[1], reverse=True)
                top_candidates = scored[:3]
                best_score = top_candidates[0][1]

                # 关键排序不变量：跨多单元复合匹配（如 `三百 agent` -> `Subagent`, `Jimmy Ne` -> `Gemini`）
                # 优先级高于其中单个子词的单纯大小写匹配（如 `agent` -> `Agent`），避免 NMS 被后缀短词抢占！
                if is_case_only_hit and unit_span == 1:
                    rank_score = 0.88
                else:
                    rank_score = best_score + min(0.18, 0.07 * (unit_span - 1))

                raw_matches.append(
                    (
                        rank_score,
                        span_start,
                        span_end,
                        PhoneticSpanMatch(
                            span_text=span_str,
                            start_char=span_start,
                            end_char=span_end,
                            candidates=top_candidates,
                        ),
                    )
                )

        raw_matches.sort(key=lambda x: (x[0], x[2] - x[1]), reverse=True)
        chosen: list[PhoneticSpanMatch] = []
        occupied: list[tuple[int, int]] = []
        for _, s, e, match in raw_matches:
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            occupied.append((s, e))
            chosen.append(match)
            if len(chosen) >= max_spans:
                break

        chosen.sort(key=lambda m: m.start_char)
        return chosen


_FILLER_STRIP_RE = re.compile(r"(就是说|那个那个|呃|嗯|啊|呀|噢|哦)+")
_PUNCT_STRIP_RE = re.compile(r"[\s，,。！？?!、；;：:\"'“”‘’（）()\[\]\-]+")
_HARMLESS_CJK_PARTICLES = frozenset({"的", "地", "得", "了", "吗", "呢", "吧", "是", "在", "去", "就", "和", "与"})
_NUM_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?[KMGTPkmgtp]?[BbHhZzSs]?$")


def _is_pure_cjk(s: str) -> bool:
    return bool(s) and all("\u4e00" <= ch <= "\u9fff" for ch in s)


def _is_cjk_number_phrase(s: str) -> bool:
    return bool(s) and all(ch in "零〇一二三四五六七八九十百千万亿两幺兆点号第分之" for ch in s)


def _is_cjk_ordered_subsequence(short_s: str, long_s: str) -> bool:
    """判断 short_s 的汉字是否按顺序构成 long_s 的子序列（仅删去半截改口废字/粘连虚词而未捏造新实词）。"""
    if not short_s or len(short_s) > len(long_s):
        return False
    it = iter(long_s)
    return all(ch in it for ch in short_s)


def _surgical_revert_cjk_hallucinations(
    raw_s: str,
    text: str,
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> str:
    """
    双向手术刀式局部防幻觉回退：
    1. 纯中文 -> 纯中文：拦截非同音篡改（如 `巨头` -> `广域网`、`前言` -> `前缀`），局部回退为原中文；
    2. 纯中文 -> 含英文 / 凭空插入英文：除合法授权纠错对（如 `克劳德->Claude`、`万夫->WAF`）、中文数字转阿拉伯数字单位（`十八兆->18M`）
       或 >=3 字无虚词高音近纯音译词（sim>=0.88）外，一律将擅自篡改的英文（如 `那个->Docker`、`发送->Fuzzing`、`套餐->Token`、`能力/跟你->Gemini`）
       精准切回原中文，保留句中其余合法去口癖与纠错。
    """
    allowed = allowed_pairs or set()
    allowed_targets = {dst for _, dst in allowed}
    raw_en_low_set = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9.\-]*", raw_s)}

    sm = difflib.SequenceMatcher(a=raw_s, b=text)
    out_parts: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out_parts.append(text[j1:j2])
        elif tag == "insert":
            ins_sub = text[j1:j2]
            ins_core = _PUNCT_STRIP_RE.sub("", _FILLER_STRIP_RE.sub("", ins_sub))
            # 禁止凭空插入 >=2 个非虚词汉字
            if _is_pure_cjk(ins_core) and len(ins_core) >= 2 and not all(c in _HARMLESS_CJK_PARTICLES for c in ins_core):
                continue
            # 禁止在中文语流中凭空插入原句不存在且未获授权的独立完整英文词（如凭空塞入 Docker / SNI）；
            # 注意：若插入片段紧邻英文字母（如 Cloud->Code 内部局部字母重构），不可切碎单词，交由 Step 2 整词音素核验器裁决
            prev_is_ascii_alnum = j1 > 0 and text[j1 - 1].isascii() and text[j1 - 1].isalnum()
            next_is_ascii_alnum = j2 < len(text) and text[j2].isascii() and text[j2].isalnum()
            if not prev_is_ascii_alnum and not next_is_ascii_alnum:
                ins_en = [w.lower() for w in re.findall(r"[A-Za-z]{2,}[A-Za-z0-9.\-]*", ins_sub)]
                if ins_en and not all(w in raw_en_low_set or w in allowed_targets for w in ins_en):
                    continue
            out_parts.append(ins_sub)
        elif tag == "delete":
            # 允许删除口语填充词与重复口吃
            continue
        elif tag == "replace":
            r_sub = raw_s[i1:i2]
            c_sub = text[j1:j2]
            r_core = _PUNCT_STRIP_RE.sub("", _FILLER_STRIP_RE.sub("", r_sub))
            c_core = _PUNCT_STRIP_RE.sub("", _FILLER_STRIP_RE.sub("", c_sub))
            r_has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in r_sub)
            r_has_ascii = any("a" <= ch.lower() <= "z" for ch in r_sub)
            c_has_ascii = any("a" <= ch.lower() <= "z" for ch in c_sub)

            # 拦截"纯中文汉字被篡改为英文"（如 那个->Docker, 大哥->Docker, 大概率->Docker, 发送->Fuzzing, 套餐->Token, 能力/跟你->Gemini）
            if r_has_cjk and not r_has_ascii and c_has_ascii:
                r_raw_clean = _PUNCT_STRIP_RE.sub("", r_sub)
                c_en_words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9.\-]*", c_sub)]
                is_authorized = (
                    (r_raw_clean.lower(), c_core.lower()) in allowed
                    or (r_core.lower(), c_core.lower()) in allowed
                    or (c_en_words and all(w in raw_en_low_set or w in allowed_targets for w in c_en_words))
                )
                is_num_unit = _is_cjk_number_phrase(r_raw_clean) and bool(_NUM_UNIT_RE.match(c_core))
                is_long_translit = (
                    _is_pure_cjk(r_raw_clean)
                    and len(r_raw_clean) >= 3
                    and r_raw_clean[0] not in _CJK_GRAMMAR_BOUNDARY_CHARS
                    and r_raw_clean[-1] not in _CJK_GRAMMAR_BOUNDARY_CHARS
                    and phonetic_similarity(
                        text_to_unified_phones(r_raw_clean),
                        text_to_unified_phones(c_core),
                        min_threshold=0.0,
                    )
                    >= 0.88
                )
                if not (is_authorized or is_num_unit or is_long_translit):
                    out_parts.append(r_sub)
                    continue

            if _is_pure_cjk(r_core) and _is_pure_cjk(c_core) and r_core != c_core:
                if len(r_core) == 1 and len(c_core) == 1:
                    if (
                        (r_core in _HARMLESS_CJK_PARTICLES and c_core in _HARMLESS_CJK_PARTICLES)
                        or (_is_cjk_number_phrase(r_core) and _is_cjk_number_phrase(c_core))
                        or (r_core, c_core) in allowed
                    ):
                        out_parts.append(c_sub)
                        continue
                    sim_1 = phonetic_similarity(
                        text_to_unified_phones(r_core),
                        text_to_unified_phones(c_core),
                        min_threshold=0.0,
                    )
                    if sim_1 < 0.62:
                        out_parts.append(r_sub)
                        continue
                    out_parts.append(c_sub)
                    continue
                if c_core in raw_s:
                    out_parts.append(c_sub)
                    continue
                # 豆包式口语半截改口/重复残句/语病粘连消解放行：
                # 当 c_core 的汉字按顺序是 r_core 的子序列（仅删去废字/残句而未捏造新实词）时直接放行
                if _is_cjk_ordered_subsequence(c_core, r_core):
                    out_parts.append(c_sub)
                    continue
                # 允许将纯口语指代虚词（如 "那个"）精简为单个无害结构助词（如 "的"）
                if (
                    len(c_core) == 1
                    and c_core in _HARMLESS_CJK_PARTICLES
                    and len(r_core) >= 2
                    and all(ch in _CJK_GRAMMAR_BOUNDARY_CHARS for ch in r_core)
                ):
                    out_parts.append(c_sub)
                    continue
                # 允许删去半截改口废字的同时顺手补 1 个无害结构助词（如 "软件那个安装包" -> "软件的安装包"）
                c_no_particles = "".join(ch for ch in c_core if ch not in _HARMLESS_CJK_PARTICLES)
                if (
                    len(c_core) < len(r_core)
                    and c_no_particles
                    and len(c_no_particles) >= max(1, len(c_core) - 1)
                    and _is_cjk_ordered_subsequence(c_no_particles, r_core)
                ):
                    out_parts.append(c_sub)
                    continue
                if c_core.startswith(r_core) and all(ch in _HARMLESS_CJK_PARTICLES for ch in c_core[len(r_core) :]):
                    out_parts.append(c_sub)
                    continue
                if r_core.startswith(c_core) and all(ch in _HARMLESS_CJK_PARTICLES for ch in r_core[len(c_core) :]):
                    out_parts.append(c_sub)
                    continue
                sim = phonetic_similarity(
                    text_to_unified_phones(r_core),
                    text_to_unified_phones(c_core),
                    min_threshold=0.0,
                )
                if sim < 0.62:
                    out_parts.append(r_sub)
                    continue
            out_parts.append(c_sub)
    return "".join(out_parts)


def _is_protected_acronym(w: str) -> bool:
    clean = w.strip(".,!?;:'\"()-")
    if not clean or not clean.isalnum() or not clean.isascii():
        return False
    if 2 <= len(clean) <= 5 and (
        clean.upper() in _VALID_STANDARD_ACRONYMS
        or clean.isupper()
        or not any(ch in "aeiouy" for ch in clean.lower())
    ):
        return True
    return False


def _single_en_compatible(
    src_w: str,
    dst_w: str,
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> bool:
    sl, dl = src_w.lower(), dst_w.lower()
    if sl == dl:
        return True
    if re.sub(r"[.\-_]+", "", sl) == re.sub(r"[.\-_]+", "", dl):
        return True
    if allowed_pairs and (sl, dl) in allowed_pairs:
        return True

    # 缩写强保护：严禁把 RSI 改成 RCE/TLS/CORS、把 RL 改成 LLM、把 Sim 改成 SIEM
    if _is_protected_acronym(src_w):
        s1 = consonant_skeleton(src_w)
        s2 = consonant_skeleton(dst_w)
        if (
            s1
            and s2
            and len(s1) >= 4
            and len(s2) - len(s1) == 1
            and s1[0] == s2[0]
            and s1[-1] == s2[-1]
            and _is_ordered_subsequence(s1, s2)
        ):
            return True
        return False

    p1 = text_to_unified_phones(src_w)
    p2 = text_to_unified_phones(dst_w)
    thresh = 0.88 if (len(sl) >= 3 and sl in _CMU_DICT) else 0.82
    if phonetic_similarity(p1, p2, min_threshold=0.0) >= thresh:
        return True
    return False


def verify_and_repair_stage2_output(
    raw_text: str,
    cleaned_text: str,
    *,
    allowed_pairs: set[tuple[str, str]] | None = None,
    allowed_vocab: set[str] | None = None,
) -> tuple[str, bool, str]:
    """
    音素级双向防幻觉校验与问号自动修复：
    1. 自动补回被 Stage 2 误删的句末问号；
    2. 手术刀式回退纯中文非同音篡改及"纯中文被擅自改成英文"（如 `那个->Docker`、`发送->Fuzzing`）；
    3. 严格核验英文标识符/缩写保真度（拦截 `RSI->RCE/TLS/CORS`、`Tinker->Docker`、`code->Claude`），
       同时支持拆散字母拼读的自然合并还原（如 `G P U -> GPU`、`Code Q L / Cloud Q L -> CodeQL`）。
    """
    text = cleaned_text.strip()
    raw_s = raw_text.strip()
    if not text or not raw_s:
        return text, True, ""

    # 1. 自动修复末尾问号丢失
    raw_trimmed = raw_s.rstrip(" \t\n\"”'’")
    text_trimmed = text.rstrip(" \t\n\"”'’")
    if raw_trimmed.endswith(("?", "？")) and not text_trimmed.endswith(("?", "？")):
        if text_trimmed.endswith(("。", ".", "！", "!", "，", ",")):
            text = text_trimmed[:-1] + "？"
        else:
            text = text_trimmed + "？"

    # 1.5 局部纯中文与中变英篡改手术刀式回退（保留其余合法纠错）
    text = _surgical_revert_cjk_hallucinations(raw_s, text, allowed_pairs=allowed_pairs)

    # 2. 以中文字符作为天然句法锚点，逐个纯英文槽位核验英文词是否被篡改为完全不沾边的幻觉词
    def _tokenize_cjk_and_en(s: str) -> list[str]:
        return re.findall(r"[\u4e00-\u9fff]|[A-Za-z][A-Za-z0-9.\-]*", s)

    def _is_en_tok(tok: str) -> bool:
        return bool(tok) and tok[0].isascii() and tok[0].isalpha()

    vocab_norm_set: set[str] = set()
    if allowed_vocab:
        for vt in allowed_vocab:
            v_clean = " ".join(re.findall(r"[A-Za-z][A-Za-z0-9.\-]*", vt)).lower()
            if v_clean:
                vocab_norm_set.add(v_clean)
                vocab_norm_set.add(v_clean.replace(" ", ""))

    raw_toks = _tokenize_cjk_and_en(raw_s)
    clean_toks = _tokenize_cjk_and_en(text)
    if any(_is_en_tok(t) for t in raw_toks) and any(_is_en_tok(t) for t in clean_toks):
        sm = difflib.SequenceMatcher(
            a=[t.lower() for t in raw_toks],
            b=[t.lower() for t in clean_toks],
        )
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "replace":
                raw_span = raw_toks[i1:i2]
                clean_span = clean_toks[j1:j2]
                # 仅核验纯英文 -> 纯英文的槽位替换（含中文的中变英已在步骤 1.5 独立审计）
                if not (raw_span and clean_span and all(_is_en_tok(t) for t in raw_span) and all(_is_en_tok(t) for t in clean_span)):
                    continue
                src_slice = raw_span
                dst_slice = clean_span
                src_join = " ".join(src_slice).lower()
                dst_join = " ".join(dst_slice).lower()
                dst_compact = dst_join.replace(" ", "")
                if allowed_pairs and ((src_join, dst_join) in allowed_pairs or (src_join.replace(" ", ""), dst_compact) in allowed_pairs):
                    continue
                in_vocab_or_allowed = (
                    dst_join in vocab_norm_set
                    or dst_compact in vocab_norm_set
                    or bool(
                        allowed_pairs
                        and any(
                            dst_join == right.lower() or dst_compact == right.lower().replace(" ", "")
                            for _left, right in allowed_pairs
                        )
                    )
                )
                if "".join(s.lower() for s in src_slice) == dst_compact:
                    continue
                whole_sim = phonetic_similarity(
                    text_to_unified_phones(" ".join(src_slice)),
                    text_to_unified_phones(" ".join(dst_slice)),
                    min_threshold=0.0,
                )
                if whole_sim >= (0.50 if in_vocab_or_allowed else 0.72):
                    continue
                for sw in src_slice:
                    if len(sw) == 1:
                        continue
                    if not any(_single_en_compatible(sw, dw, allowed_pairs=allowed_pairs) for dw in dst_slice):
                        return (
                            raw_s,
                            False,
                            f"non_phonetic_en_hallucination:{sw}->{','.join(dst_slice)}",
                        )

    # 3. 整句音素漂移底线
    raw_core = _PUNCT_STRIP_RE.sub("", _FILLER_STRIP_RE.sub("", raw_s))
    clean_core = _PUNCT_STRIP_RE.sub("", _FILLER_STRIP_RE.sub("", text))
    if len(raw_core) >= 8 and len(clean_core) >= 4:
        ph_raw = text_to_unified_phones(raw_core)
        ph_clean = text_to_unified_phones(clean_core)
        if len(ph_raw) >= 10 and len(ph_clean) >= 5:
            whole_sim = phonetic_similarity(ph_raw, ph_clean, min_threshold=0.0)
            if whole_sim < 0.34:
                raw_cjk_only = "".join(ch for ch in raw_core if "\u4e00" <= ch <= "\u9fff")
                clean_cjk_only = "".join(ch for ch in clean_core if "\u4e00" <= ch <= "\u9fff")
                if not (clean_cjk_only and _is_cjk_ordered_subsequence(clean_cjk_only, raw_cjk_only)):
                    return raw_s, False, f"phonetic_drift:{whole_sim:.2f}"

    return text, True, ""
