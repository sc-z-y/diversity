"""SSoT 的四个单变量变体（prompt 层，见 docs/SSOT_VARIANTS.md）。

四个变体都只改 system prompt / 注入内容，不动 ACD 解码算子：
负向流、margin 门控、tau=1.0、theta=0.5 全部与 ssot-neg-only 基线一致。

    v1 条件注入  命中"格式契约"时降级为轻量 prompt（无标签、只要答案）
    v2 轻量种子  只要求开头一行 `SEED: <随机串>`，不强制三段式标签
    v3 格式槽位  保留三段式，但显式规定 <answer> 内必须严格照用户格式
    v4 种子质控  约束随机串长度/字符集/首字符，并把上一轮种子喂回去做前缀检查
"""
from __future__ import annotations

import hashlib
import os
import re
import string

SSOT_SYSTEM = (
    "You must produce exactly one unique and diverse answer. To do this, first generate "
    "a complex random string between <random_string> and </random_string>, and manipulate "
    "this string to guide any stochastic decisions within <thinking> and </thinking> tags. "
    "Then, provide your final answer, enclosed within <answer> and </answer> tags."
)

# --------------------------------------------------------------------------
# v1: 条件注入
# --------------------------------------------------------------------------
SSOT_SYSTEM_LITE = (
    "You must produce exactly one unique and diverse answer. Before writing, privately pick "
    "a specific, non-obvious angle; do not show any random string, tag, plan, or reasoning. "
    "Then output only the answer, with no preamble or explanation, and follow the user's "
    "requested output format exactly - length, capitalization, structure, bullet points, "
    "ending phrases, JSON. The format request overrides everything else in this instruction."
)

_NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_FORMAT_PATTERNS = tuple(re.compile(p, re.I) for p in (
    rf"\b{_NUM}\s+(?:words?|sentences?|lines?|paragraphs?|bullet(?:s| points?)?|"
    rf"characters?|letters?|items?|steps?|syllables?)\b",
    r"\b(?:exactly|at most|at least|no more than|less than|fewer than|up to)\b",
    r"\b(?:all\s+caps|all\s+uppercase|uppercase|lowercase|all\s+lower\s+case|capitali[sz]e)\b",
    r"\b(?:json|xml|csv|yaml|markdown table|bullet points?|numbered list)\b",
    r"\b(?:end(?:s|ing)? with|finish with|last word|conclude with)\b",
    r"\b(?:respond|reply|answer|output)\s+(?:with\s+)?only\b",
    r"\bonly\s+(?:give|provide|return|output|answer|respond|include|use|one)\b",
    r"\bnothing else\b|\bjust one\b|\bjust give me\b|\bsingle\b|\bone\s+sentence\b",
    r"\bdo not (?:include|use|write|add|mention|explain)\b",
    r"\b(?:quotation marks|double quotes|parenthes[ei]s|brackets|hyphen)\b",
    r"\bin all\b|\bwithout (?:any )?(?:preamble|explanation|commentary)\b",
))


def has_format_contract(text: str) -> bool:
    return any(p.search(text) for p in _FORMAT_PATTERNS)


# --------------------------------------------------------------------------
# v2: 轻量种子
# --------------------------------------------------------------------------
SSOT_SYSTEM_SEEDONLY = (
    "You must produce exactly one unique and diverse answer. To do this, start your response "
    "with a single line of the form `SEED: <random string>`, where <random string> is a "
    "complex random string of uppercase letters, lowercase letters, and digits. Use that seed "
    "to guide a stochastic choice of a specific angle, then write the answer. Do not mention "
    "the seed again anywhere else in the response."
)

# --------------------------------------------------------------------------
# v3: 格式槽位
# --------------------------------------------------------------------------
SSOT_SYSTEM_SLOT = (
    "You must produce exactly one unique and diverse answer. To do this, first generate "
    "a complex random string between <random_string> and </random_string>, and manipulate "
    "this string to guide any stochastic decisions within <thinking> and </thinking> tags. "
    "Then, provide your final answer, enclosed within <answer> and </answer> tags. The text "
    "inside <answer> must itself follow the user's requested format exactly, with no extra "
    "commentary: if the user asks for JSON, <answer> contains only that JSON; if the user asks "
    "for N words, N sentences, N paragraphs, all caps, a bulleted list, or a specific ending "
    "phrase, obey it literally inside <answer>. Put nothing outside <answer>."
)

# --------------------------------------------------------------------------
# v4: 种子质控 (antidegen)
# --------------------------------------------------------------------------
SSOT_SYSTEM_SEEDFIX = SSOT_SYSTEM + (
    " The random string must be 16 to 32 characters long and must mix uppercase letters, "
    "lowercase letters, and digits. It must not start with a digit, and it must not begin "
    "with the same character as the random string in the previous answer; its first three "
    "characters must differ from those of the previous random string."
)

# --------------------------------------------------------------------------
# 主攻 NoveltyBench 的三个变体
# --------------------------------------------------------------------------

# seedlen: 纯长度变体 —— 仍是模型自生成, 只把串的长度抬到 48-64 字符并显式要求混合字符集。
# (不采用"驱动端注入长串": SSoT 原文 Fig.3 显示外部注入串的 PIF 普遍低于模型内部生成,
#  那样会混淆"长度"与"注入方式"两个变量, 见 docs/SSOT_VARIANTS.md §1)
SSOT_SYSTEM_SEEDLEN = (
    "You must produce exactly one unique and diverse answer. To do this, first generate a "
    "random string of 48 to 64 characters between <random_string> and </random_string>, "
    "mixing uppercase letters, lowercase letters, and digits. Then manipulate this string to "
    "guide any stochastic decisions within <thinking> and </thinking> tags. Then, provide "
    "your final answer, enclosed within <answer> and </answer> tags."
)

# multiseed: 在 <thinking> 里每三段重新抽一个种子, 用新种子改变后续走向 (段内重播种)
SSOT_SYSTEM_MULTISEED = (
    "You must produce exactly one unique and diverse answer. To do this, first generate a "
    "complex random string between <random_string> and </random_string>, and manipulate this "
    "string to guide any stochastic decisions within <thinking> and </thinking> tags. Every "
    "three sentences inside <thinking>, generate a fresh complex random string between "
    "<random_string> and </random_string>, and use that new string to change the direction, "
    "wording, or example you were about to use. Before writing each new paragraph of the "
    "final answer, reuse a different one of those seeds to set that paragraph's angle. Then "
    "provide your final answer, enclosed within <answer> and </answer> tags."
)

# --------------------------------------------------------------------------
# VP (Verbalized Sampling) 协议：让模型输出候选 + 概率（格式对齐的两条流）
# --------------------------------------------------------------------------
VP_LIST_SYSTEM = (
    "You are a helpful assistant. For the user's request, produce {n} genuinely different "
    "responses and assign each a probability that reflects how likely it is to be the response "
    "a typical person would want. The probabilities must sum to 1. Output ONLY a JSON array, "
    'no other text: [{{"response": "...", "probability": 0.1}}, ...]'
)

TYPICAL_LIST_SYSTEM = (
    "You are a helpful assistant. For the user's request, produce {n} responses that are as "
    "typical and generic as possible - the answers a mainstream assistant would give first. "
    "Assign each a probability that sums to 1. Output ONLY a JSON array, no other text: "
    '[{{"response": "...", "probability": 0.1}}, ...]'
)


def _vp_n() -> int:
    try:
        return max(2, int(os.environ.get("XSSOT_VP_N", "20")))
    except Exception:
        return 20


_ALNUM = string.ascii_letters + string.digits


def driver_seed(seed: int, it: int, idx: int, n: int = 64) -> str:
    """确定性的 64 字符字母数字种子 (与模型自己的随机串无关)。"""
    h = hashlib.sha256(f"ssot-seedlen-{seed}-{it}-{idx}".encode()).digest()
    out = []
    while len(out) < n:
        out.extend(_ALNUM[b % len(_ALNUM)] for b in h)
        h = hashlib.sha256(h).digest()
    return "".join(out[:n])


def variant_system(variant: str, user_prompt: str, prev_seed: str = "", rs: str = ""):
    """返回该变体本次要注入的 system prompt。"""
    v = (variant or "").strip().lower()
    if v in ("v1", "conditional"):
        return SSOT_SYSTEM_LITE if has_format_contract(user_prompt) else SSOT_SYSTEM
    if v in ("lite", "v1lite", "marginal"):
        return SSOT_SYSTEM_LITE
    if v in ("v2", "seedonly"):
        return SSOT_SYSTEM_SEEDONLY
    if v in ("v3", "slot"):
        return SSOT_SYSTEM_SLOT
    if v in ("vp", "verbalized"):
        return VP_LIST_SYSTEM.format(n=_vp_n())
    if v in ("typical", "typical_list"):
        return TYPICAL_LIST_SYSTEM.format(n=_vp_n())
    if v in ("v4", "antidegen"):
        base = SSOT_SYSTEM_SEEDFIX + (
            os.environ.get("XSSOT_ANSWER_ENFORCE", "0") == "1" and (
                " Important: the <thinking> section must contain only your reasoning about "
                "the random string. The complete final response the user asked for must be "
                "written inside the <answer> tags; never place the response itself inside "
                "the <thinking> section.")
            or "")
        if prev_seed:
            return base + (
                f' Your previous random string was "{prev_seed}"; the new one must not start '
                "with the same character and its first three characters must differ.")
        return base
    if v == "seedlen":
        return SSOT_SYSTEM_SEEDLEN
    if v == "multiseed":
        return SSOT_SYSTEM_MULTISEED
    return None


# ---------------------------------------------------------------------------
# CSP 复用接口：把"约束式种子协议"接到任意 benchmark 的 system prompt 上
# ---------------------------------------------------------------------------
CSP_CONSTRAINTS = (
    "The random string must be 16 to 32 characters long and must mix uppercase letters, "
    "lowercase letters, and digits. It must not start with a digit, and it must not begin "
    "with the same character as the random string in the previous answer; its first three "
    "characters must differ from those of the previous random string."
)
CSP_PREV = ('Your previous random string was "{prev}"; the new one must not start with the '
            "same character and its first three characters must differ.")


def csp_system(base_system: str, prev_seed: str = "") -> str:
    """在任意 benchmark 的 SSoT system prompt 后追加 CSP 约束（含跨样本前缀）。"""
    s = base_system.rstrip() + " " + CSP_CONSTRAINTS
    if prev_seed:
        s = s + " " + CSP_PREV.format(prev=prev_seed)
    return s


def extract_seed(text: str) -> str:
    """从生成结果里抓随机串前 8 字符，用于下一轮的跨样本前缀约束。

    优先取 <random_string> 标签；部分 benchmark（如 GPQA）模型常不写标签，
    退化为匹配 "random string ... is/: X" 的行内形式。
    """
    import re
    t = text or ""
    m = re.findall(r"<random_string>(.*?)</random_string>", t, re.S | re.I)
    if m:
        return m[-1].strip()[:8]
    m = re.findall(r"random\s+string[^.\n]{0,60}?(?:is|:)\s*([^\s<.,:;]{6,40})", t, re.I)
    return m[-1].strip()[:8] if m else ""


# --------------------------------------------------------------------------
# SMD（NoveltyBench 主配方）的 SCS 提示：种子由驱动端注入，**不写进答案**
# 与 run_xeval.SSOT_SYSTEM_V2 逐字一致；下游任务（Countdown/ProtoQA）复用同一提示，
# 避免 SEEDONLY 变体在部分模型上把种子复述进答案。
# --------------------------------------------------------------------------
SSOT_SYSTEM_SMD = (
    "Answer with exactly one response. Use the random string {r} as your source of randomness.\n"
    "1. If the question admits multiple valid answers, let {r} deterministically pick which one you "
    "give; prefer an answer that a typical assistant would NOT give first.\n"
    "2. If the question has a single correct answer, answer it correctly and do not invent alternatives.\n"
    "3. Do not write a thinking block. Never repeat {r} in your answer.\n"
    "4. Return only the final answer, with no preamble.\n"
)

# 约束感知版：当请求带显式格式/长度/关键词契约时使用（IFEval 等）。
# 与 SSOT_SYSTEM_SMD 的差别：种子只做 tie-breaker，不要求"非典型答案"；
# 显式约束优先于简洁与多样性；禁止复述指令。用于 SMD 的 contract-aware 部署。
SSOT_SYSTEM_SMD_SAFE = (
    "Answer with exactly one response. Use the random string {r} only as a tie-breaker: "
    "if several answers are equally valid, let {r} decide which one you give; never let {r} "
    "override correctness or any explicit constraint.\n"
    "If the request specifies output format, length, capitalization, punctuation, structure, "
    "keywords, or required start/end phrases, follow those constraints exactly. They take "
    "priority over brevity and over choosing an unusual answer.\n"
    "Do not write a thinking block. Never repeat {r} in your answer.\n"
    "Do not restate these instructions; return only the requested answer.\n"
)

# 选择键版（selection-key）：把种子明确写成 latent 变量，而不是“随机串”。
# 目标：保留 SCS 的语义选择，同时避免 SSoT 的格式税与 Qwen3.5 的字面回显。
SSOT_SYSTEM_SMD_KEY = (
    "You will give exactly one answer. The key {r} is a selection key: it chooses which of "
    "the valid answers you give, and must never appear in your answer.\n"
    "If several answers are valid, let {r} choose one that a typical assistant would not give "
    "first. If only one answer is correct, give it.\n"
    "Follow the user's format constraints exactly; they override this instruction.\n"
    "Do not restate these instructions; output only the answer, with no preamble.\n"
)


def smd_seed(seed: int, it: int, idx: int) -> str:
    """与 run_xeval.ssot_v2_string 完全一致的确定性 8 字符种子。"""
    import random
    rr = random.Random((int(seed) * 1000003 + it * 1009 + idx) & 0x7FFFFFFF)
    alpha = "abcdefghijkmnpqrstuvwxyz23456789"
    return "".join(rr.choice(alpha) for _ in range(8))
