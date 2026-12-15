#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
确定性零延迟中文逆文本规范化引擎 (`chinese_itn.py` — Inverse Text Normalization)

核心设计不变量（耗时 < 0.2ms，同时覆盖 Stage 1 零延迟快路与 Stage 2 输出）：
1. 专有词、术语、成语与口语概数零误伤：
   - 预锁定保护"千问"、"三网"、"二维码"、"二进制"、"零信任"、"直截了当"、"百分百"、"周一..周日"；
   - 预锁定保护相邻递增口语概数（如"两三次"、"八九个"、"一两千"、"四五十条"），严禁误拼成"23次"、"89个"；
   - 预锁定保护日常虚指"一"（如"一个套餐"、"测一下"、"高一点"、"只发一遍"、"不差这一次"），同时放行"1个 T / 1G / 1.5 / 第1轮"。
2. 严格汉语位权递减文法切分（根除贪婪连吞 Bug）：
   - 按千->百->十->个位权状态机最长合法前缀消费，支持口语高位简读（"一百八->180"、"两千五->2500"）；
   - 个位或简读位一旦闭合立即终止，精准切开"一百八十八一个月 -> 188一个月"、"二百八一年 -> 280一年"、"一百一个月 -> 100一个月"。
3. 钟点时间 vs 小数精确消歧：
   - "晚上八点四十" -> "晚上8点40"（绝不误转为小数"8.4"）；
   - "二点五" / "零点六B" -> "2.5" / "0.6B"；
   - 多段点分 IP / 版本号："一九二点一六八点五点一八零" -> "192.168.5.180"、"幺七二" -> "172"、"九九二九" -> "9929"、"百分之九十" -> "90%"。
"""
from __future__ import annotations

import re

_DIGIT_MAP: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "幺": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# 严格逐位报数允许的数字字（不含"两"，"两"只出现在基数词+量词中）
_SERIAL_DIGIT_CHARS = frozenset("零〇一二三四五六七八九幺")
_CARDINAL_DIGIT_CHARS = frozenset("零〇一二两三四五六七八九")
_UNIT_CHARS = frozenset("十百千万亿")
_ALL_NUM_CHARS = _SERIAL_DIGIT_CHARS | _CARDINAL_DIGIT_CHARS | _UNIT_CHARS

# 1. 受保护固定词汇、术语、成语、星期、口语概数与日常虚指"一"（最长优先匹配掩码）
_FIXED_PROTECTED_WORDS: tuple[str, ...] = (
    "第一性原理", "第一时间", "第一手", "第一线", "第一方", "第二方", "第三方",
    "十六进制", "十进制", "八进制", "二进制", "二维码", "一维码",
    "一模一样", "独一无二", "一清二楚", "一干二净", "一举两得", "一石二鸟",
    "一目了然", "一塌糊涂", "一针见血", "一步到位", "一劳永逸", "一席之地",
    "直截了当", "自相矛盾", "举一反三", "接二连三", "三心二意", "三言两语",
    "三番五次", "四面八方", "五花八门", "乱七八糟", "七上八下", "九牛一毛",
    "十全十美", "十有八九", "百发百中", "百思不得", "千方百计", "千变万化",
    "成千上万", "万无一失", "一刀切", "一条龙", "一揽子", "一系列", "一方面",
    "一会儿", "一块儿", "一辈子", "零信任", "零知识", "零拷贝", "零延迟",
    "零成本", "零配置", "零样本", "零门槛", "零打扰", "百分百",
    "千问", "百炼", "百川", "百度", "三网", "三路", "双路", "双线",
    "一维", "二维", "三维", "四维", "三方", "二重", "三重", "三角",
    "三元", "二元", "一元", "归零", "清零", "万一", "唯一", "统一", "同一", "一一",
)

_FIXED_WORDS_SORTED = sorted(set(_FIXED_PROTECTED_WORDS), key=len, reverse=True)

_PROTECT_MASTER_RE = re.compile(
    "|".join(
        [
            # (a) 固定专有词与成语
            "(?:" + "|".join(re.escape(w) for w in _FIXED_WORDS_SORTED) + ")",
            # (b) 星期 / 周 / 礼拜
            r"(?:星期|礼拜|周)[一二三四五六日天]",
            # (c) 无前导系数的副词/音译"千万"（如"千万别"、"千万二点五"）
            r"(?<![一二两三四五六七八九十百零〇])千万",
            # (d) 相邻递增口语概数（如"两三次"、"八九个"、"一两千"、"四五十条"）
            r"(?<![零〇一二两三四五六七八九十百千万亿幺])"
            r"(?:一二|一两|二三|两三|三四|四五|五六|六七|七八|八九)"
            r"(?:[十百千万亿]|[个位名条次遍天年岁块刀元倍轮步层行页秒分时点成代张台套种款家多来])",
            # (e) 日常口语指代"这两个 / 那两个 / 哪两个"保持自然汉字
            r"[这那哪]两个(?![\s]*[TGMBKtgmbk](?![A-Za-z]))",
            # (f) 日常虚指单字"一"（排除后接英文容量单位如"一个 T / 一个G"及小数如"一点五"）
            r"(?<![第零〇一二两三四五六七八九十百千万亿点幺])"
            r"一(?:个(?![\s]*[TGMBKtgmbk](?![A-Za-z]))|下|些|点(?![零〇一二三四五六七八九幺])|"
            r"起|定|样|般|直|种|套|次|遍|款|会|边|时|再|并|律|旦|概|共|致|同|向|味|度|旁|生|世|阵)",
        ]
    )
)

# "一百一年 / 一百一个月" 防误简读后缀：百/千/万后跟"一"再接此类时间/个体词时，"一"属于后面的"一年/一个月"而非 110
_AMBIGUOUS_ONE_MEASURE_PREFIXES = (
    "个月", "年", "天", "周", "礼拜", "辈子", "个人", "台", "条", "套", "次", "遍", "下",
)

# 单字数字允许转阿拉伯数字的后随明确计量单位/量词，或前导序数/符号标记
_SINGLE_NUM_FOLLOW_UNITS_RE = re.compile(
    r"^(?:[\s]*[TGMBKtgmbk](?![A-Za-z])|[\s]*(?:Hz|hz|ms|fps|px|dB)\b|"
    r"个|位|名|条|台|套|张|行|页|轮|步|层|倍|次|遍|天|年|岁|月|号|日|"
    r"秒|分钟|分|小时|点|刀|美金|美元|块|元|兆|叉|成|代|款|种|家|颗|台|支|份|项|级|期|批)"
)
_SINGLE_NUM_PRECEDE_CHARS = frozenset("第正负前后近满超破")

_CLOCK_PREFIX_RE = re.compile(r"(?:早上|上午|中午|下午|晚上|傍晚|凌晨|夜里|半夜|今早|今晚|明早|明晚|定在|约在|到了)$")


def _digits_to_str(s: str) -> str:
    return "".join(str(_DIGIT_MAP[ch]) for ch in s)


def _consume_section_under_10k(text: str, pos: int, *, allow_colloquial_short: bool = True) -> tuple[int | None, int]:
    """
    严格按汉语 <10000 位权递减文法（千->百->十->个）从 text[pos:] 消费最长合法前缀。
    一旦个位或口语简读位闭合立即停止，绝不吞入紧随其后的下一词首字（如"一百八十八一个月"在第二个"八"处精确停止）。
    """
    n = len(text)
    i = pos
    total = 0
    has_any = False
    highest_unit = 0  # 1000 | 100 | 10
    saw_zero_bridge = False

    # 1. 千位: [1..9]千
    if i + 1 < n and text[i] in _CARDINAL_DIGIT_CHARS and _DIGIT_MAP[text[i]] > 0 and text[i + 1] == "千":
        total += _DIGIT_MAP[text[i]] * 1000
        i += 2
        has_any = True
        highest_unit = 1000

        # 口语简读："两千五" (=2500)，条件：后接单个 [1..9] 且其后不是单位字
        if (
            allow_colloquial_short
            and i < n
            and text[i] in _SERIAL_DIGIT_CHARS
            and _DIGIT_MAP[text[i]] > 0
            and (i + 1 >= n or text[i + 1] not in _UNIT_CHARS)
        ):
            rem_after = text[i + 1 :]
            if not (text[i] == "一" and rem_after.startswith(_AMBIGUOUS_ONE_MEASURE_PREFIXES)):
                total += _DIGIT_MAP[text[i]] * 100
                return total, i + 1
            return total, i

    # 千->十/个 之间的零桥接
    if has_any and i < n and text[i] in ("零", "〇"):
        if i + 1 < n and text[i + 1] in _CARDINAL_DIGIT_CHARS | {"十"}:
            saw_zero_bridge = True
            i += 1

    # 2. 百位: [1..9]百（仅当尚未经零桥接跳过百位时合法）
    if not saw_zero_bridge and i + 1 < n and text[i] in _CARDINAL_DIGIT_CHARS and _DIGIT_MAP[text[i]] > 0 and text[i + 1] == "百":
        total += _DIGIT_MAP[text[i]] * 100
        i += 2
        has_any = True
        highest_unit = 100

        # 口语简读："一百八" / "二百八一年" (=280 + "一年")
        if (
            allow_colloquial_short
            and i < n
            and text[i] in _SERIAL_DIGIT_CHARS
            and _DIGIT_MAP[text[i]] > 0
            and (i + 1 >= n or text[i + 1] not in _UNIT_CHARS)
        ):
            rem_after = text[i + 1 :]
            if not (text[i] == "一" and rem_after.startswith(_AMBIGUOUS_ONE_MEASURE_PREFIXES)):
                total += _DIGIT_MAP[text[i]] * 10
                return total, i + 1
            return total, i

    # 百->个 之间的零桥接（如"一百零八"）
    if has_any and not saw_zero_bridge and i < n and text[i] in ("零", "〇"):
        if i + 1 < n and text[i + 1] in _CARDINAL_DIGIT_CHARS and _DIGIT_MAP[text[i + 1]] > 0:
            saw_zero_bridge = True
            i += 1

    # 3. 十位: ([1..9])?十
    if i < n and text[i] == "十" and not has_any:
        total += 10
        i += 1
        has_any = True
        highest_unit = 10
    elif (
        i + 1 < n
        and text[i] in _CARDINAL_DIGIT_CHARS
        and _DIGIT_MAP[text[i]] > 0
        and text[i] != "两"
        and text[i + 1] == "十"
        and (not has_any or highest_unit == 100 or (highest_unit == 1000 and saw_zero_bridge))
    ):
        total += _DIGIT_MAP[text[i]] * 10
        i += 2
        has_any = True
        highest_unit = 10
        saw_zero_bridge = False

    # 4. 个位: [0..9]
    if not has_any:
        if i < n and text[i] in _CARDINAL_DIGIT_CHARS | {"幺"}:
            return _DIGIT_MAP[text[i]], i + 1
        return None, pos
    else:
        # 已有高位时，只有在"刚消费完十位"或"显式经过了零桥接（如一百零八/一千零五）"时才允许继续消费个位！
        if (highest_unit == 10 or saw_zero_bridge) and i < n and text[i] in _SERIAL_DIGIT_CHARS and _DIGIT_MAP[text[i]] > 0:
            total += _DIGIT_MAP[text[i]]
            i += 1

    return total, i


def _consume_cardinal_number(text: str, pos: int) -> tuple[str | None, int]:
    """
    解析从 text[pos:] 开始的完整中文数字表达式（支持亿/万位权、口语简读及 >=2 位逐位报数串）。
    返回 (转换后的字符串表示, 结束下标)。
    """
    n = len(text)
    if pos >= n or text[pos] not in _ALL_NUM_CHARS:
        return None, pos

    # 禁止裸单位字（百/千/万/亿 前面无系数，如"几千刀"中的"千"、"上百个"中的"百"）单独转数字
    if text[pos] in ("百", "千", "万", "亿"):
        return None, pos

    # 先尝试探测是否为纯逐位报数串（>=2 位，完全不含 十/百/千/万/亿 且不含"两"，如"九九二九"、"幺七二"、"二零二六"）
    j = pos
    while j < n and text[j] in _SERIAL_DIGIT_CHARS:
        j += 1
    if (j - pos) >= 2 and (j >= n or text[j] not in _UNIT_CHARS):
        return _digits_to_str(text[pos:j]), j

    # 位权基数词解析（支持 亿 -> 万 -> 个节）
    i = pos
    yi_val: int | None = None
    wan_val: int | None = None

    sec_val, next_i = _consume_section_under_10k(text, i, allow_colloquial_short=True)
    if sec_val is None:
        return None, pos

    if next_i < n and text[next_i] == "亿":
        yi_val = sec_val
        i = next_i + 1
        # 亿后口语简读如"一亿五" -> "1.5亿"
        if (
            i < n
            and text[i] in _SERIAL_DIGIT_CHARS
            and _DIGIT_MAP[text[i]] > 0
            and (i + 1 >= n or text[i + 1] not in _UNIT_CHARS)
        ):
            rem_after = text[i + 1 :]
            if not (text[i] == "一" and rem_after.startswith(_AMBIGUOUS_ONE_MEASURE_PREFIXES)):
                d = _DIGIT_MAP[text[i]]
                return f"{yi_val}.{d}亿", i + 1
            return f"{yi_val}亿", i
        if i < n and text[i] in ("零", "〇"):
            i += 1
        sec2, next_i2 = _consume_section_under_10k(text, i, allow_colloquial_short=True)
        if sec2 is not None and next_i2 < n and text[next_i2] == "万":
            wan_val = sec2
            i = next_i2 + 1
        elif sec2 is not None:
            return str(yi_val * 100_000_000 + sec2), next_i2
        else:
            return f"{yi_val}亿", i
    elif next_i < n and text[next_i] == "万":
        wan_val = sec_val
        i = next_i + 1
    else:
        return str(sec_val), next_i

    # 处理带"万"的后续尾节
    if wan_val is not None:
        # 口语简读如"一万二" -> "1.2万"（或无尾节"四万" -> "4万"，符合中文母语防数零眼花习惯）
        if i >= n or text[i] not in _ALL_NUM_CHARS:
            prefix_yi = f"{yi_val}亿" if yi_val else ""
            return f"{prefix_yi}{wan_val}万", i
        if (
            text[i] in _SERIAL_DIGIT_CHARS
            and _DIGIT_MAP[text[i]] > 0
            and (i + 1 >= n or text[i + 1] not in _UNIT_CHARS)
        ):
            rem_after = text[i + 1 :]
            prefix_yi = f"{yi_val}亿" if yi_val else ""
            if not (text[i] == "一" and rem_after.startswith(_AMBIGUOUS_ONE_MEASURE_PREFIXES)):
                d = _DIGIT_MAP[text[i]]
                return f"{prefix_yi}{wan_val}.{d}万", i + 1
            return f"{prefix_yi}{wan_val}万", i

        saw_zero = False
        if text[i] in ("零", "〇"):
            saw_zero = True
            i += 1
        tail_val, tail_end = _consume_section_under_10k(text, i, allow_colloquial_short=True)
        base_num = (yi_val or 0) * 100_000_000 + wan_val * 10_000
        if tail_val is not None and (tail_val >= 1000 or saw_zero):
            return str(base_num + tail_val), tail_end
        prefix_yi = f"{yi_val}亿" if yi_val else ""
        return f"{prefix_yi}{wan_val}万", (i - 1 if saw_zero else i)

    return str(sec_val), next_i


def _should_convert_single_char_num(ch: str, text: str, start: int, end: int) -> bool:
    """判定单个汉字数字（如单字"三"、"两"、"二"、"一"）是否处于明确计量/编号语境中应当转为阿拉伯数字。"""
    prev_ch = text[start - 1] if start > 0 else ""
    after = text[end:]

    # 1) 紧跟在英文字母/连字符/空格后的型号或协议编号（如 "CN二->CN2", "Hy二->Hy2", "Qwen三->Qwen3"）
    before_trim = text[:start].rstrip(" ")
    if before_trim and before_trim[-1].isascii() and (before_trim[-1].isalpha() or before_trim[-1] in "-_/"):
        return True

    # 2) 前导序数或范围符号（如 "第七轮->第7轮", "第三个->第3个", "正负五行->正负5行"）
    if prev_ch in _SINGLE_NUM_PRECEDE_CHARS:
        return True

    # 3) 分点列举编号（句首或句中分号/问号后："一，我怎么识别？二，我怎么诱导？" -> "1，... 2，..."）
    if after.startswith(("、", "，", ".")) and (start == 0 or prev_ch in "。！？?!；;\n"):
        if ch in "一二三四五六七八九":
            return True

    # 4) 单字"幺"仅在技术报数中作为 1 使用
    if ch == "幺":
        return True

    # 5) 后随明确计量量词或英文技术单位（如 "5个账号"、"3倍"、"2个 T"、"1个 T"、"6月"、"5G"）
    if _SINGLE_NUM_FOLLOW_UNITS_RE.match(after):
        if ch == "一":
            # 单字"一"仅在后接英文容量/频率单位（含"一个 T / 一个G"）或明确物理货币度量时转 1
            if re.match(
                r"^(?:(?:个)?[\s]*[TGMBKtgmbk](?![A-Za-z])|[\s]*(?:Hz|hz|ms|fps|px|dB)\b|刀|美金|美元|兆|倍)",
                after,
            ):
                return True
            return False
        return True

    return False


_PERCENT_RE = re.compile(
    r"百分之(百|[零〇一二两三四五六七八九十百千万亿幺]+(?:点[零〇一二三四五六七八九幺]+)?)"
)
_MULTI_DOT_RE = re.compile(
    r"[零〇一二三四五六七八九十百幺]+(?:点[零〇一二三四五六七八九十百幺]+){2,}"
)


def _parse_segment_str(seg: str) -> str:
    val, end_idx = _consume_cardinal_number(seg, 0)
    if val is not None and end_idx == len(seg):
        return val
    if all(c in _SERIAL_DIGIT_CHARS for c in seg):
        return _digits_to_str(seg)
    return seg


def normalize_chinese_numerals(text: str) -> str:
    """
    将文本中的口述中文数字确定性转换为自然阿拉伯数字表示，耗时 < 0.2ms。
    """
    if not text or not any(ch in text for ch in "零〇一二两三四五六七八九十百千万亿幺"):
        return text

    # Step 1: 掩码锁定专有词、固定术语、成语、星期、口语概数与日常虚指"一"
    placeholders: list[str] = []

    def _mask_cb(m: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"\x00{idx}\x00"

    work = _PROTECT_MASTER_RE.sub(_mask_cb, text)

    # Step 2: 百分比转换（"百分之九十" -> "90%"，"百分之零点五" -> "0.5%"，"百分之百" -> "100%"）
    def _pct_cb(m: re.Match[str]) -> str:
        body = m.group(1)
        if body == "百":
            return "100%"
        if "点" in body:
            int_p, frac_p = body.split("点", 1)
            return f"{_parse_segment_str(int_p)}.{_digits_to_str(frac_p)}%"
        return f"{_parse_segment_str(body)}%"

    work = _PERCENT_RE.sub(_pct_cb, work)

    # Step 3: 多段点分串（IP 地址 / 三段版本号，如 "一九二点一六八点五点一八零" -> "192.168.5.180"）
    def _multidot_cb(m: re.Match[str]) -> str:
        parts = m.group(0).split("点")
        return ".".join(_parse_segment_str(p) for p in parts)

    work = _MULTI_DOT_RE.sub(_multidot_cb, work)

    # Step 4: 从左到右扫描位权基数词、逐位报数串、钟点时间与小数
    out: list[str] = []
    i = 0
    n = len(work)
    while i < n:
        ch = work[i]
        if ch == "\x00":
            end_ph = work.find("\x00", i + 1)
            if end_ph != -1:
                out.append(work[i : end_ph + 1])
                i = end_ph + 1
                continue

        if ch in _ALL_NUM_CHARS:
            num_str, next_i = _consume_cardinal_number(work, i)
            if num_str is not None and next_i > i:
                consumed_len = next_i - i

                # 检查是否后接"点"构成【钟点时间】或【小数】
                if next_i + 1 < n and work[next_i] == "点" and work[next_i + 1] in _ALL_NUM_CHARS:
                    frac_val, frac_end = _consume_cardinal_number(work, next_i + 1)
                    if frac_val is not None and frac_end > next_i + 1:
                        frac_raw = work[next_i + 1 : frac_end]
                        prefix_context = "".join(out)[-6:]
                        is_clock_time = (
                            any(u in frac_raw for u in "十百")
                            or (frac_end < n and work[frac_end] in ("分", "钟"))
                            or bool(_CLOCK_PREFIX_RE.search(prefix_context))
                        )
                        if is_clock_time:
                            out.append(f"{num_str}点{frac_val}")
                            i = frac_end
                            continue
                        elif all(c in _SERIAL_DIGIT_CHARS for c in frac_raw):
                            out.append(f"{num_str}.{_digits_to_str(frac_raw)}")
                            i = frac_end
                            continue

                # 多字数词（如"四十"、"九九二九"、"幺七二"、"一百八"、"十个"中的"十"）无条件转阿拉伯数字；
                # 单字数字（如"十"本身数值=10无条件转，1..9/零则按语境量词/编号规则精准判定）
                if consumed_len >= 2 or work[i] == "十" or _should_convert_single_char_num(work[i], work, i, next_i):
                    out.append(num_str)
                    # 收拢被语音拆散的 "C N 2" -> "CN2" 中的前导单字母紧邻空格在 Stage 2 处理，此处保持原边界
                else:
                    out.append(work[i:next_i])
                i = next_i
                continue

        out.append(ch)
        i += 1

    res = "".join(out)

    # Step 5: 还原受保护固定词与虚指短语
    for idx, orig in enumerate(placeholders):
        res = res.replace(f"\x00{idx}\x00", orig)

    return res
