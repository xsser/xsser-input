#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
网络安全与红蓝对抗专业术语确定性归一引擎 (`security_terms.py`)

耗时 < 0.15ms，同时作用于：
1. 边说边出字实时流式预览 (`transcribe_streaming_partial`)
2. 双段式第一阶段极速初稿 (`transcribe_draft`)
3. 第二阶段全文自检终稿 (`self_check_and_correct`)

解决两大高频痛点：
- 中英混说切英语发音器官前的短暂气口停顿被声学模型误插句号（如 "或者说是。 Pen test" -> "或者说是 Pentest"）；
- 复合安全专有名词被拆成普通英语双词或小写（如 "pen test / Pen test / pan test -> Pentest"，"cyber strike / cyberstrike -> CyberStrike"）。
"""
from __future__ import annotations

import re

# 1. 中文引导词后紧跟气口误断句号 + 英文技术词的粘连修复
#    例如："比如说。 CyberStrike" / "或者说是。 Pen test" -> "比如说 CyberStrike" / "或者说是 Pen test"
_PREMATURE_PERIOD_BEFORE_EN_RE = re.compile(
    r"(比如说|或者说是|或者是|比如|例如|像是|叫做|叫|使用|用那个|用|通过|结合|针对|"
    r"做个|做一个|做一下|跑个|跑一下|测一下|测试一下|扫一下|挖个|打个|利用)"
    r"\s*[。．.]+\s*(?=[A-Za-z0-9])"
)

# 2. 网络安全复合词、工具名与漏洞术语确定性规范化规则（大小写不敏感，带严格词边界）
_COMPOUND_SECURITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), repl)
    for pat, repl in [
        # Pentest 及其词形变化与常见近音英文误听
        (r"(?<![A-Za-z0-9])(?:pen|pan)\s*[-_]?\s*tests(?![A-Za-z0-9])", "Pentests"),
        (r"(?<![A-Za-z0-9])(?:pen|pan)\s*[-_]?\s*testing(?![A-Za-z0-9])", "Pentesting"),
        (r"(?<![A-Za-z0-9])(?:pen|pan)\s*[-_]?\s*tester(s)?(?![A-Za-z0-9])", r"Pentester\1"),
        (r"(?<![A-Za-z0-9])(?:pen|pan)\s*[-_]?\s*test(?![A-Za-z0-9])", "Pentest"),
        (r"(?:喷|盆|潘)\s*test(?![A-Za-z0-9])", "Pentest"),
        # CyberStrike / Cobalt Strike / CrowdStrike
        (r"(?<![A-Za-z0-9])(?:cyber|saber|sabre)\s*[-_]?\s*strike(?![A-Za-z0-9])", "CyberStrike"),
        (r"赛博\s*strike(?![A-Za-z0-9])", "CyberStrike"),
        (r"(?<![A-Za-z0-9])cobalt\s*[-_]?\s*strike(?![A-Za-z0-9])", "Cobalt Strike"),
        (r"(?<![A-Za-z0-9])crowd\s*[-_]?\s*strike(?![A-Za-z0-9])", "CrowdStrike"),
        # 红队、扫描、审计与逆向高频工具规范写法
        (r"(?<![A-Za-z0-9])burp\s*[-_]?\s*suite(?![A-Za-z0-9])", "Burp Suite"),
        (r"(?<![A-Za-z0-9])(?:code|cloud)\s*[-_]?\s*q\s*l(?![A-Za-z0-9])", "CodeQL"),
        (r"(?<![A-Za-z0-9])sql\s*[-_]?\s*map(?![A-Za-z0-9])", "SQLMap"),
        (r"(?<![A-Za-z0-9])n\s*map(?![A-Za-z0-9])", "Nmap"),
        (r"(?<![A-Za-z0-9])mass\s*[-_]?\s*scan(?![A-Za-z0-9])", "Masscan"),
        (r"(?<![A-Za-z0-9])meta\s*[-_]?\s*sploit(?![A-Za-z0-9])", "Metasploit"),
        (r"(?<![A-Za-z0-9])meter\s*[-_]?\s*preter(?![A-Za-z0-9])", "Meterpreter"),
        (r"(?<![A-Za-z0-9])mimi\s*[-_]?\s*katz(?![A-Za-z0-9])", "Mimikatz"),
        (r"(?<![A-Za-z0-9])blood\s*[-_]?\s*hound(?![A-Za-z0-9])", "BloodHound"),
        (r"(?<![A-Za-z0-9])sharp\s*[-_]?\s*hound(?![A-Za-z0-9])", "SharpHound"),
        (r"(?<![A-Za-z0-9])crack\s*[-_]?\s*map\s*[-_]?\s*exec(?![A-Za-z0-9])", "CrackMapExec"),
        (r"(?<![A-Za-z0-9])net\s*[-_]?\s*exec(?![A-Za-z0-9])", "NetExec"),
        (r"(?<![A-Za-z0-9])brute\s*[-_]?\s*ratel(?![A-Za-z0-9])", "Brute Ratel"),
        (r"(?<![A-Za-z0-9])evil\s*[-_]?\s*ginx(?![A-Za-z0-9])", "Evilginx"),
        (r"(?<![A-Za-z0-9])go\s*[-_]?\s*phish(?![A-Za-z0-9])", "Gophish"),
        (r"(?<![A-Za-z0-9])wire\s*[-_]?\s*shark(?![A-Za-z0-9])", "Wireshark"),
        (r"(?<![A-Za-z0-9])cyber\s*[-_]?\s*chef(?![A-Za-z0-9])", "CyberChef"),
        (r"(?<![A-Za-z0-9])sub\s*[-_]?\s*finder(?![A-Za-z0-9])", "Subfinder"),
        (r"(?<![A-Za-z0-9])dir\s*[-_]?\s*search(?![A-Za-z0-9])", "dirsearch"),
        (r"(?<![A-Za-z0-9])ferox\s*[-_]?\s*buster(?![A-Za-z0-9])", "feroxbuster"),
        (r"(?<![A-Za-z0-9])go\s*[-_]?\s*buster(?![A-Za-z0-9])", "Gobuster"),
        (r"(?<![A-Za-z0-9])interact\s*[-_]?\s*sh(?![A-Za-z0-9])", "Interactsh"),
        (r"(?<![A-Za-z0-9])sem\s*[-_]?\s*grep(?![A-Za-z0-9])", "Semgrep"),
        (r"(?<![A-Za-z0-9])ida\s+pro(?![A-Za-z0-9])", "IDA Pro"),
        (r"(?<![A-Za-z0-9])ghidra(?![A-Za-z0-9])", "Ghidra"),
        (r"(?<![A-Za-z0-9])nuclei(?![A-Za-z0-9])", "Nuclei"),
        (r"(?<![A-Za-z0-9])yakit(?![A-Za-z0-9])", "Yakit"),
        (r"(?<![A-Za-z0-9])caido(?![A-Za-z0-9])", "Caido"),
        (r"(?<![A-Za-z0-9])shodan(?![A-Za-z0-9])", "Shodan"),
        (r"(?<![A-Za-z0-9])fofa(?![A-Za-z0-9])", "FOFA"),
        (r"(?<![A-Za-z0-9])censys(?![A-Za-z0-9])", "Censys"),
        (r"(?<![A-Za-z0-9])zoom\s*[-_]?\s*eye(?![A-Za-z0-9])", "ZoomEye"),
        # Webshell / Shellcode / 漏洞载体与组件名
        (r"(?<![A-Za-z0-9])web\s*[-_]?\s*shell(s)?(?![A-Za-z0-9])", r"Webshell\1"),
        (r"(?<![A-Za-z0-9])shell\s*[-_]?\s*code(s)?(?![A-Za-z0-9])", r"Shellcode\1"),
        (r"(?<![A-Za-z0-9])ant\s*[-_]?\s*sword(?![A-Za-z0-9])", "AntSword"),
        (r"(?<![A-Za-z0-9])fast\s*[-_]?\s*json(?![A-Za-z0-9])", "Fastjson"),
        (r"(?<![A-Za-z0-9])web\s*[-_]?\s*logic(?![A-Za-z0-9])", "WebLogic"),
        (r"(?<![A-Za-z0-9])think\s*[-_]?\s*php(?![A-Za-z0-9])", "ThinkPHP"),
        (r"(?<![A-Za-z0-9])log\s*4\s*j(?![A-Za-z0-9])", "Log4j"),
        (r"(?<![A-Za-z0-9])log\s*4\s*shell(?![A-Za-z0-9])", "Log4Shell"),
        (r"(?<![A-Za-z0-9])spring\s*4\s*shell(?![A-Za-z0-9])", "Spring4Shell"),
        (r"(?<![A-Za-z0-9])shiro(?![A-Za-z0-9])", "Shiro"),
        (r"(?<![A-Za-z0-9])kerberos(?![A-Za-z0-9])", "Kerberos"),
        (r"(?<![A-Za-z0-9])dc\s*[-_]?\s*sync(?![A-Za-z0-9])", "DCSync"),
        (r"(?<![A-Za-z0-9])(?:zero|0)\s*[-_]?\s*day(s)?(?![A-Za-z0-9])", r"0-day\1"),
        (r"(?:零|林)\s*day(?![A-Za-z0-9])", "0-day"),
        (r"(?<![A-Za-z0-9])1\s*[-_]?\s*day(?![A-Za-z0-9])", "1-day"),
        (r"(?<![A-Za-z0-9])n\s*[-_]?\s*day(?![A-Za-z0-9])", "N-day"),
        (r"(?<![A-Za-z0-9])sql\s+i(?![A-Za-z0-9])", "SQLi"),
        (r"(?<![A-Za-z0-9])sqli(?![A-Za-z0-9])", "SQLi"),
        (r"(?<![A-Za-z0-9])s\s*s\s*r\s*f(?![A-Za-z0-9])", "SSRF"),
        (r"(?<![A-Za-z0-9])c\s*s\s*r\s*f(?![A-Za-z0-9])", "CSRF"),
        (r"(?<![A-Za-z0-9])s\s*s\s*t\s*i(?![A-Za-z0-9])", "SSTI"),
        (r"(?<![A-Za-z0-9])x\s*x\s*e(?![A-Za-z0-9])", "XXE"),
        (r"(?<![A-Za-z0-9])x\s*s\s*s(?![A-Za-z0-9])", "XSS"),
        (r"(?<![A-Za-z0-9])r\s*c\s*e(?![A-Za-z0-9])", "RCE"),
        (r"(?<![A-Za-z0-9])i\s*d\s*o\s*r(?![A-Za-z0-9])", "IDOR"),
        (r"(?<![A-Za-z0-9])xsser(?![A-Za-z0-9])", "xsser"),
    ]
)


def normalize_security_terms(text: str) -> str:
    """对识别文本做零副作用的网络安全英文复合词合并、规范大小写与中英气口误断句号修复。"""
    if not text:
        return text
    out = _PREMATURE_PERIOD_BEFORE_EN_RE.sub(r"\1 ", text)
    if not any(c.isascii() and c.isalpha() for c in out):
        return out
    for rx, repl in _COMPOUND_SECURITY_PATTERNS:
        out = rx.sub(repl, out)
    return out
