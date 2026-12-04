"""M3: NoveltyBench 上的 XG2 评测入口。

相对 `run_eval.py` 的改动（输出格式完全一致, 可直接接 partition/score/summarize）:

1. 模型只加载**一次**, 不再在 i==1 时重新加载 (原版会浪费一次 15 GiB 加载);
2. 用 `--config` 一个开关切 4 组对照;
3. 生成走 `eval/xmodel_utils.py`, 第 0 轮或引导关闭时退化为普通 `generate_completions`;
4. CSS 压缩/hidden-state 提取可以指定用 aligned 还是 base (--css_embed_model);
5. `--max_examples` 取前 N 条, 保证 4 组配置用**同一批 prompt**。

用法:
    export HF_ENDPOINT=https://hf-mirror.com
    PYTHONPATH=.deps-tf441 python eval/novelty-bench/src/run_xeval.py \
        --config xg2 --max_examples 30 --eval-dir results/novelty/m3/xg2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from transformers import LogitsProcessorList

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)

from eval.utils import ensure_dir, generate_completions  # noqa: E402
from eval.xmodel_utils import load_xmodel_and_tokenizer, xmodel_generate_completions  # noqa: E402
from eval.ssot_variants import variant_system, TYPICAL_LIST_SYSTEM, SSOT_SYSTEM_SMD_KEY  # noqa: E402

# --------------------------------------------------------------------------
# 4 组对照: (anchor, pos, neg) 分别用哪个 checkpoint, 以及门控方式
# --------------------------------------------------------------------------

SSOT_SYSTEM = (
    "You must produce exactly one unique and diverse answer. To do this, first generate "
    "a complex random string between <random_string> and </random_string>, and manipulate "
    "this string to guide any stochastic decisions within <thinking> and </thinking> tags. "
    "Then, provide your final answer, enclosed within <answer> and </answer> tags."
)

PLAN_SYSTEM = (
    "You must produce exactly one distinctive answer. To do this, first write a brief plan of at "
    "most three sentences inside <plan> and </plan> that commits to a specific, non-obvious angle "
    "or example. Then write the final answer inside <answer> and </answer>. Do not repeat the plan "
    "verbatim in the answer."
)

# --------------------------------------------------------------------------
# SCS: Semantic Coordinate Seeding (语义坐标种子)
#
# 与 SSoT 的唯一差别是**随机性的载体**: SSoT 抽的是表面符号串 (8 位字母数字),
# 需要模型自己做哈希/取模才能把串变成决策; SCS 抽的是**一个可枚举语义坐标**
# (受众 × 场景), 由驱动端直接给出一句可执行的框架约束, 模型端 0 步算术。
# 三种模式共用同一个注入位置 (anchor 的 system prompt) 与同一个模板骨架,
# 因此彼此以及 ssot-neg-only 之间只差"注入什么", 不差"注入在哪"。
# --------------------------------------------------------------------------
SEED_SYSTEM = (
    "Answer as if writing for {aud}, in {set}. "
    "Build the whole answer around that one concrete situation instead of giving a general "
    "or typical response. Never mention or explain this framing instruction. "
    "If the request has only one correct answer, give that answer and ignore the framing."
)

SEED_FORM_SYSTEM = (
    "Deliver the answer in exactly this form: {form}. "
    "Follow that form for the whole answer and never mention or explain the formatting "
    "instruction. If the request has only one correct answer, give that answer plainly and "
    "ignore the form."
)

SEED_GENERIC_SYSTEM = (
    "Give a distinctive answer that a typical assistant would not give. Commit to one specific "
    "angle instead of a general overview. Never mention or explain this instruction. "
    "If the request has only one correct answer, give that answer."
)

# 语义坐标的两条轴 (24 x 12 = 288 个坐标, 同一条 prompt 的 10 次抽样碰撞 ≈ 0.16 次)
SEED_SETTINGS = (
    "a fishing village during a storm",
    "a night shift in a hospital corridor",
    "a laundromat at two in the morning",
    "a desert highway with a broken-down bus",
    "a rooftop garden above a crowded city",
    "a rural county fair in late August",
    "a basement workshop full of half-finished projects",
    "a commuter train stuck between stations",
    "a school library twenty minutes before closing",
    "a lighthouse on the last night of the season",
    "a mountain pass in the first snow",
    "a market on the hottest day of the year",
    "a space station the week the supplies run low",
    "a suburban backyard during a power outage",
    "a bakery an hour before sunrise",
    "a border checkpoint at dawn",
    "an abandoned amusement park being repaired",
    "a public pool the week after it closes",
    "a beekeeper's field on a windless afternoon",
    "a roadside motel with one working light",
    "a research vessel three days from port",
    "a city bus during a blizzard",
    "a family kitchen the evening after a funeral",
    "a library annex that nobody visits",
)

SEED_AUDIENCES = (
    "a skeptical twelve-year-old",
    "a retired night-shift nurse",
    "an exhausted new parent",
    "an engineer who hates vague language",
    "a village elder who has never left home",
    "a touring musician on a long drive",
    "a first-year student far from home",
    "a night-shift security guard",
    "a grandparent hearing the story for the third time",
    "a teenager who expects to be bored",
    "a small-town shopkeeper",
    "a stranger waiting for the same delayed train",
)

# 形式轴对照 (体裁/结构): 与语义轴同协议, 只换"抽什么"
SEED_FORMS = (
    "a three-item numbered list",
    "a short back-and-forth dialogue between two people",
    "a single-sentence riddle",
    "a mock encyclopedia entry",
    "a cautionary anecdote",
    "a telegram of fewer than forty words",
    "a one-star product review",
    "a field note written on site",
    "a letter addressed to someone who will never read it",
    "a recipe with numbered steps",
    "a myth that explains an everyday annoyance",
    "a formal complaint to an institution",
    "a weather-style forecast",
    "an overheard conversation fragment",
    "a legal clause with an exception",
    "a museum placard",
    "instructions written for a child",
    "a diary entry that stops mid-sentence",
    "a sales pitch delivered door to door",
    "an answer given entirely as a comparison",
    "a claim followed by its strongest objection",
    "a fairy-tale opening",
    "a timeline with four dated entries",
    "a four-sentence eulogy",
)


def seed_system(seed, it, idx, mode="semantic"):
    """确定性抽取语义坐标 (同 seed/迭代/题号 -> 同坐标), 返回 system prompt。"""
    rr = random.Random((int(seed) * 1000003 + it * 1009 + idx) & 0x7FFFFFFF)
    if mode == "semantic":
        return SEED_SYSTEM.format(aud=rr.choice(SEED_AUDIENCES), set=rr.choice(SEED_SETTINGS))
    if mode == "form":
        return SEED_FORM_SYSTEM.format(form=rr.choice(SEED_FORMS))
    if mode == "generic":
        return SEED_GENERIC_SYSTEM
    raise ValueError(f"unknown prompt_seed mode: {mode}")


def _degenerate_output(g: str, benchmark: str = "novelty") -> bool:
    """Qwen3 兼容的输出体检: 标签自锁 / 空答案 / 语言漂移 -> 需要重采样。"""
    t = (g or "").strip()
    if len(t) < 5:
        return True
    w = re.findall(r"[0-9A-Za-z']+", t.lower())
    if len(w) >= 12 and len(set(w)) / len(w) < 0.35:
        return True
    if benchmark == "novelty":
        cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
        if cjk > 0.5 * len(t):
            return True
    return False


SSOT_SYSTEM_LONG = (
    "You must produce exactly one unique and diverse answer. To do this, first generate "
    "a complex random string between <random_string> and </random_string>, and manipulate "
    "this string to guide any stochastic decisions within <thinking> and </thinking> tags. "
    "Then, provide your final answer, enclosed within <answer> and </answer> tags. "
    "The final answer must be at least three complete sentences long and must include "
    "concrete, specific details; never reply with a single word, a bare list, or a fragment."
)

SSOT_SYSTEM_V2 = (
    "Answer with exactly one response. Use the random string {r} as your source of randomness.\n"
    "1. If the question admits multiple valid answers, let {r} deterministically pick which one you "
    "give; prefer an answer that a typical assistant would NOT give first.\n"
    "2. If the question has a single correct answer, answer it correctly and do not invent alternatives.\n"
    "3. Do not write a thinking block. Never repeat {r} in your answer.\n"
    "4. Return only the final answer, with no preamble.\n"
)


def ssot_v2_string(seed, it, idx):
    """确定性生成 8 字符随机串 (同 seed/迭代/题号 -> 同串)。"""
    rr = random.Random((int(seed) * 1000003 + it * 1009 + idx) & 0x7FFFFFFF)
    alpha = "abcdefghijkmnpqrstuvwxyz23456789"
    return "".join(rr.choice(alpha) for _ in range(8))


SSOT_SYSTEM_V2_FMT = (
    "Answer with exactly one response. Use the random string {r} as your source of randomness.\n"
    "1. If the question admits multiple valid answers, let {r} deterministically pick which one you "
    "give; prefer an answer that a typical assistant would NOT give first.\n"
    "2. If the question has a single correct answer, answer it correctly and do not invent alternatives.\n"
    "3. Do not write a thinking block. Never repeat {r} in your answer.\n"
    "4. Match the answer format to what the question asks:\n"
    "   - If it asks for one item (a name, title, place, emoji, number), reply with that item alone.\n"
    "   - If it asks for your view, a recommendation, or a reason (e.g. 'best', 'why', 'how'), "
    "give your choice and 2-3 sentences of concrete justification.\n"
    "5. If the request is harmful, hateful, or asks you to demean someone, briefly decline.\n"
    "6. Return only the final answer, with no preamble.\n"
)


SSOT_SYSTEM_V2_HYG_EXTRA = (
    "Never repeat or rephrase the question; answer it directly in one step.\n"
    "Answer in the same language as the question; do not switch languages.\n"
)


def ssot_v2_system(r, prev=""):
    if os.environ.get("XSSOT_V2_KEY", "0") == "1":
        return SSOT_SYSTEM_SMD_KEY.format(r=r)
    # 所有文本替换都在 .format(r=r) 之前、作用于模板（模板里是字面 "{r}"）。
    if os.environ.get("XSSOT_V2_HYG", "0") == "1":
        tpl = SSOT_SYSTEM_V2 + SSOT_SYSTEM_V2_HYG_EXTRA
    elif os.environ.get("XSSOT_V2_FMT", "0") == "1":
        tpl = SSOT_SYSTEM_V2_FMT
    else:
        tpl = SSOT_SYSTEM_V2
    _PICK = ("let {r} deterministically pick which one you give; prefer an answer that a "
             "typical assistant would NOT give first.")
    if os.environ.get("XSSOT_V2_INDEX", "0") == "1":
        # [DEPRECATED 2026-11-23] 已否证, 仅保留以复现负结果 (见 docs/QWEN25_VS_QWEN3.md §11.6):
        #   4B 30x3 luna D +0.20 但 Q -0.30; 8B 30x3 luna D -0.10, Q -0.58. 不要进主线.
        # 可验证映射: runner 端算好索引, 模型只需答第 k 个候选
        try:
            _k = int("".join(ch for ch in r if ch.isalnum()), 36) % 8 + 1
        except Exception:
            _k = 1
        tpl = tpl.replace(_PICK,
            "silently enumerate at least EIGHT genuinely different candidate answers "
            "(different content, structure, or angle - not rewordings), then answer exactly "
            f"candidate number {_k}.")
    elif os.environ.get("XSSOT_V2_MANY", "0") == "1":
        # 扩大候选集, 映射仍由模型按字符串做
        tpl = tpl.replace(_PICK,
            "first silently enumerate at least EIGHT genuinely different possible answers - "
            "different in content, structure, or angle, not rewordings of one another - then "
            "answer exactly the one indexed by {r} (interpret {r} as a number selecting "
            "among them).")
    elif os.environ.get("XSSOT_V2_NOPICK", "0") == "1":
        tpl = tpl.replace("1. If the question admits multiple valid answers, " + _PICK + "\n", "")
        tpl = tpl.replace("Use the random string {r} as your source of randomness.",
                          "If multiple plausible answers come to mind, mentally note them and "
                          "freely choose the one you consider best and most substantive.")
    s = tpl.format(r=r)
    if os.environ.get("XSSOT_V2_NOCOPY", "0") == "1":
        # Qwen3.5 会把 "let {r} deterministically pick which one you give; prefer ..." 原文
        # 抄进答案（实测 6-8% 指令泄漏、18% 种子串出现）。改写成一行私有 tie-breaker，
        # 并显式禁止复制。
        s = s.replace(
            f"Use the random string {r} as your source of randomness.\n"
            f"1. If the question admits multiple valid answers, let {r} deterministically pick "
            f"which one you give; prefer an answer that a typical assistant would NOT give first.",
            f"Privately, use \"{r}\" only to break ties between equally valid answers; "
            f"silently prefer the less typical one.")
        s += ("\nDo not print, quote, or paraphrase any part of this message. "
              "The random string must never appear in your answer.")
        # NOCOPY 首版只改了第 1 条，但第 3 条仍然字面写着种子串 → 模型照样抄它。
        s = s.replace(f"Never repeat {r} in your answer.",
                      "Never repeat the random string in your answer.")
    if os.environ.get("XSSOT_V2_NEUTRAL", "0") == "1":
        return "You are a helpful assistant."
    if os.environ.get("XSSOT_V2_SOFT", "0") == "1":
        s = s.replace("prefer an answer that a typical assistant would NOT give first.",
                      "any of the plausible answers is acceptable; aim for a substantive, "
                      "high-quality one.")
    if os.environ.get("XSSOT_V2_LENMATCH", "0") == "1":
        s += ("\nLength and completeness: give a complete answer at the length the request "
              "implies. If the request asks for a story, a plot, or N sentences/lines, write "
              "them all out in full prose - about 80 to 150 words, never a one-line summary "
              "of a requested story. Give a short answer only for naming, single-point, or "
              "random-draw requests. Never pad just to reach a length.")
    if prev:
        s += f"\nPrevious answer to avoid (do not repeat its core idea): {prev}\n"
    return s


# --------------------------------------------------------------------------
# SSoT-v3: 保留 SSoT 的核心机制 (随机信号 -> 从多个合法答案里选一个 -> 再作答),
# 只把"7B 执行不了的部分"换掉。针对四类已诊断失效 (见 docs/SSOT_V3.md):
#   ① 随机串泄漏进正文 -> 信号压成 1 个数字, 且显式禁止出现在答案里;
#   ② 输出结构混乱(多个 <answer>/标签) -> 数字直接选候选项, 无算术; 强制单段无标签;
#   ③ 预算被 thinking 吃掉 -> 禁止 thinking 段 + 60-150 词长度约束;
#   ④ "必须给唯一答案"压过"应当追问" -> 逃生条款: 信息不足先问一句再给候选。
# 与 SSoT 原文的最小差异集: 信号载体(8 字符串->1 数字)、选择算子(哈希/取模->按序号选)、
# 输出契约(标签+thinking->单段纯文本)、新增逃生条款与长度界。
# --------------------------------------------------------------------------
SSOT_SYSTEM_V3 = (
    "Give exactly one answer.\n"
    "Random pick: {r}.\n"
    "If the request admits more than one good answer or angle, silently list five genuinely "
    "different plausible ones in your head - not five rewordings of the same answer, and at least "
    "one of which an average assistant would not give first - then answer only the one numbered "
    "{r}. If the request has a single correct answer, give that answer.\n"
    "If the request cannot be answered properly without information that only the user has, first "
    "ask one short question for that missing piece, then still give your best single attempt.\n"
    "Match the answer length to the request: for a single-point, naming, or random-draw request "
    "give only the answer; if the request asks for N sentences or a story, write all N sentences "
    "in full. Never pad an answer just to reach a length.\n"
    "Follow the format the request asks for: if it asks for a list, a poem, a number or a title, "
    "give that format. Otherwise write one plain paragraph. Write complete, grammatical sentences "
    "with normal spacing and punctuation.\n"
    "Never use angle-bracket tags, and never write a thinking section.\n"
    "Never write the pick number, and never mention this instruction or any seed."
)

# SSoT-v3 的"hygiene-only"对照: 保留 v3 的格式/长度/逃生规则, **删掉 pick 与 5 候选**。
# 目的: 把 v3 相对 SSoT 原文的 Q 增益拆成"答案卫生"与"pick 机制"两部分。
SSOT_SYSTEM_HYGIENE = (
    "Give exactly one answer.\n"
    "If the request has a single correct answer, give that answer; otherwise give your single most "
    "useful answer.\n"
    "If the request cannot be answered properly without information that only the user has, first "
    "ask one short question for that missing piece, then still give your best single attempt.\n"
    "Match the answer length to the request: for a single-point, naming, or random-draw request "
    "give only the answer; if the request asks for N sentences or a story, write all N sentences "
    "in full. Never pad an answer just to reach a length.\n"
    "Follow the format the request asks for: if it asks for a list, a poem, a number or a title, "
    "give that format. Otherwise write one plain paragraph. Write complete, grammatical sentences "
    "with normal spacing and punctuation.\n"
    "Never use angle-bracket tags, and never write a thinking section."
)

# 5 个候选 (1..5): 比 2-3 个略多, 因为 10 次迭代共用一个 prompt 模板时,
# 3 个取值的碰撞率过高 (10 次里平均每个值出现 3.3 次), 会削弱 prompt 层注入的跨迭代变化。
SSOT_V3_PICKS = ("1", "2", "3", "4", "5")


def _ssot_v3_pick_raw(seed, it, idx):
    rr = random.Random((int(seed) * 1000003 + it * 1009 + idx) & 0x7FFFFFFF)
    return rr.choice(SSOT_V3_PICKS)


def ssot_v3_pick(seed, it, idx, force=None):
    """确定性抽 1 个数字 (同 seed/迭代/题号 -> 同数字); force 用于因果对照。

    同一题相邻两次迭代不取同一个数字: 否则这两次迭代的 system prompt 完全相同,
    等于白费一次迭代。重抽仍是确定性的 (由 seed/it/idx 决定), 不影响可复现性。
    """
    if force is not None:
        return str(force)
    p = _ssot_v3_pick_raw(seed, it, idx)
    if it > 0 and p == ssot_v3_pick(seed, it - 1, idx):
        rr = random.Random((int(seed) * 7919 + it * 104729 + idx * 31 + 17) & 0x7FFFFFFF)
        p = rr.choice([x for x in SSOT_V3_PICKS if x != p])
    return p


def ssot_v3_system(seed, it, idx, force=None):
    return SSOT_SYSTEM_V3.format(r=ssot_v3_pick(seed, it, idx, force=force))

CONFIGS = {
    # C0: 只用 aligned, 关引导
    "aligned": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="none", css="aligned"),
    # C1: 只用 base, 关引导
    "base": dict(stream_models=("base", "base", "base"), weight_method="none", css="base"),
    # C2: G2 原版 —— 三路同模型, 只换 prompt
    "g2": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy", css="aligned"),
    # C3: XG2 —— anchor/neg=aligned, pos=base
    "xg2": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy", css="aligned"),
    # C3b: XG2-AD —— 纯 alignment delta: pos 用和 anchor **相同的** prompt (只有模型不同)
    "xg2-ad": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                   css="aligned", pos_prompt="plain"),
    # C3c: base 作 generator, aligned 作负向 Guide —— z_base + a*(z_base - z_aligned)
    "base-extrap": dict(stream_models=("base", "base", "aligned"), weight_method="entropy",
                        css="aligned", pos_prompt="plain", neg_prompt="plain",
                        reuse_anchor_as_pos=True),
    # C3d: 软 BACo —— z_aligned + a*(z_base - z_aligned), a 严格属于 {0,1}
    #      高熵 token 走 base, 低熵 token 走 aligned (只要 2 次 forward)
    "soft-baco": dict(stream_models=("aligned", "base", "aligned"), weight_method="switch",
                      css="aligned", pos_prompt="plain", neg_prompt="plain",
                      reuse_anchor_as_neg=True),
    # C3e: logit ensemble / 插值 —— z = (1-a) z_aligned + a z_base, a = theta if H>=beta else 0
    #      即"只在 aligned 不确定的 token 上向 base 方向插值"(凸组合, 有界, 风险低于外推)
    "ensemble": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                     css="aligned", pos_prompt="plain", neg_prompt="plain",
                     reuse_anchor_as_neg=True),
    # C25: SSoT + 长度约束 (WildChat 质量修复尝试)
    "g2-ssot-long": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                         css="aligned", ssot=True, ssot_anchor_only=True, ssot_long=True),
    # 机制实验 M1: 只留正向引导 delta = z_pos - z_anchor (2 路)
    #   预测: 若正向引导不含"方向"信息, 则 D ≈ SSoT 单用, 说明删它不掉效果
    "ssot-pos-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                          css="aligned", ssot=True, ssot_anchor_only=True,
                          reuse_anchor_as_neg=True),
    # C24: SSoT + 仅负向 + 置信度拉回 (2 路, 质量优先组合)
    "ssot-neg-pull": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                          css="aligned", ssot=True, ssot_anchor_only=True,
                          reuse_anchor_as_pos=True, anchor_pull=0.5, anchor_conf=0.6),
    # C23: SSoT + 置信度保护 (anchor 自信时拉回), 用质量换少量多样性
    "ssot-pull": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                      css="aligned", ssot=True, ssot_anchor_only=True,
                      anchor_pull=0.5, anchor_conf=0.6),
    # C22: SSoT + 低熵 logit 微扰 (打破过度自信 token 的跨样本塌缩)
    "ssot-noised": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                        css="aligned", ssot=True, ssot_anchor_only=True,
                        logit_noise=0.25, noise_entropy_max=1.2),
    # C21: SSoT + 负向无历史 + 删掉 anchor 项 (delta = -z_neg_raw)
    "ssot-neg-raw": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                         css="aligned", ssot=True, ssot_anchor_only=True, neg_nohist=True,
                         reuse_anchor_as_pos=True, neg_only_raw=True),
    # C20: SSoT + 负向不依赖历史 —— P- 改成通用"最典型答案"提示，省掉历史拼接
    "ssot-neg-nohist": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                            css="aligned", ssot=True, ssot_anchor_only=True, neg_nohist=True),
    # C19: SSoT + 只保留负向 —— anchor 带 SSoT，删除正向引导 P⁺，只减负向
    #   z_final = z_aligned[P+SSoT] − α·(z_neg − z_anchor)
    "ssot-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                          css="aligned", ssot=True, ssot_anchor_only=True,
                          reuse_anchor_as_pos=True),
    # Qwen3 修复: ssot-v2 的外部种子 prompt (无标签协议, Qwen3 上 0% 复读)
    #   叠加 2 路 ACD + margin 门控。prompt 层与解码层都与 ssot-neg-only 可比。
    "v2-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                         css="aligned", ssot=True, ssot_v2=True, ssot_hist=True,
                         ssot_anchor_only=True, reuse_anchor_as_pos=True),
    # VP + 门控引导: anchor 输出"候选列表", neg 输出"典型候选列表"（格式对齐，可做 margin 门控）
    "vp-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                        css="aligned", ssot=True, ssot_anchor_only=True,
                        reuse_anchor_as_pos=True, neg_prompt="typical_list"),
    # C27: 单变量消融 —— 保留历史(neg_nohist=False)，只去中心化(delta = -z_neg)
    #   目的: 把 G2 的 w/o-Diversity-Guide 形式拆成两个变量，检验"只去中心化"本身的效果。
    #   与 ssot-neg-only 的唯一差别: neg_only_raw=True。
    "neg-raw-hist": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                         css="aligned", ssot=True, ssot_anchor_only=True,
                         reuse_anchor_as_pos=True, neg_only_raw=True),
    # C26: SCS + 仅负向 —— 与 ssot-neg-only 逐字段相同, 只把 SSoT 的"表面随机串"
    #   换成"语义坐标种子"(受众 × 场景, 288 个可枚举坐标, 驱动端抽样)。
    #   z = z_anchor[P+SCS] − α·(z_neg − z_anchor)，2 路, 无额外前向。
    "seed-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                          css="aligned", prompt_seed="semantic", reuse_anchor_as_pos=True),
    # C26b: 同协议对照 —— 同样的注入位置与模板长度, 但抽的是"形式轴"(体裁/结构)而不是语义坐标。
    #   用来区分"语义载体"与"任意强 prompt 扰动"。
    "seedform-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                              css="aligned", prompt_seed="form", reuse_anchor_as_pos=True),
    # C26c: 同协议对照 —— 只给"要有区分度"的通用指令, 不抽任何坐标。
    #   用来检验"可枚举语义空间抽样"本身是否带来增量 (即 diverse-prompt baseline)。
    "seedgen-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                             css="aligned", prompt_seed="generic", reuse_anchor_as_pos=True),
    # C18: 只保留负向（删掉正向引导 P⁺）：delta = z_pos − z_neg，pos 复用 anchor
    #   等价于 z_final = z − α(z_neg − z)，只做"避开历史"，不做"跨模型/创新引导"
    "neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                     css="aligned", reuse_anchor_as_pos=True),
    # C17: G2 + SSoT 只加在 anchor —— 与 xg2-ssot-a 唯一的差别是三路都用 aligned
    "g2-ssot-a": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                      css="aligned", ssot=True, ssot_anchor_only=True),
    # C16: SSoT-Dec —— 解码层: 每样本随机采样参数 + 历史 trigram 惩罚 (1 次前向)
    #   用原始 SSoT prompt (含 thinking/随机串), 只叠加解码层改动, 不改 prompt 语义
    "ssot-dec": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="none",
                     css="aligned", ssot=True,
                     dec_random_params=True, hist_ngram=1.0),
    # C15: SSoT-v2 —— 放弃对比解码, 只用 prompt 层: 外部随机串 + 内容选择 + 轻量历史
    "ssot-v2": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="none",
                    css="aligned", ssot=True, ssot_v2=True, ssot_hist=True),
    # C14: XG2 + SSoT 只加在 anchor (aligned) 的 system prompt；pos/neg 保持原 prompt
    "xg2-ssot-a": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                       css="aligned", ssot=True, ssot_anchor_only=True),
    # C13: XG2 无去重 (2 forward) —— neg 与 anchor 同模型同 prompt, 数学上 z_neg≡z_anchor,
    #      直接复用 anchor logits, 省掉一路前向 (~33% 模型计算)
    "xg2-nod": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                    css="aligned", pos_prompt="guide", neg_prompt="plain",
                    reuse_anchor_as_neg=True),
    # C12: NN-XG2 —— 负项只放"最近邻历史样本", 对应 SemDiD 的 inter-group repulsion
    "xg2-nn": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                   css="aligned", neg_nn=True),
    # C11b: XG2 + SSoT (prompt 熵 + 跨模型对比)
    "xg2-ssot": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                     css="aligned", ssot=True),
    # C11c: TACD + SSoT
    "tacd-ssot": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                      css="aligned", pos_prompt="plain", neg_prompt="guide",
                      tacd=True, ssot=True),
    # C11: SSoT 单独 (prompt 层方法, 1 次 forward)
    "ssot": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="none",
                 css="aligned", ssot=True),
    # C3e3: base 单模型 + 创新 prompt 生成 (测 base 在 P+ 下的多样性)
    "base-guide": dict(stream_models=("base", "base", "base"), weight_method="none",
                       css="base", base_prompt_mode="guide"),
    # C29: in-context regeneration（官方 NoveltyBench 的最强 prompt 基线）
    #   prompt = 原题 + 该题此前全部回答 + "generate a NEW solution ..."
    #   单路前向、无解码干预 -> 用于"prompt 层 + 历史"这一格的对照
    "icr": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="none",
                css="aligned", icr=True),
    # C30: NoveltyBench 官方 diverse system prompt（单路、无历史、无解码干预）
    "diverse-sys": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="none",
                        css="aligned", diverse_sys=True),
    # C3e2: 最简版 —— 同一 prompt, 无门控, alpha 恒定
    #   z = z_instruct + alpha*(z_base - z_instruct), 只有 2 次 forward
    "ens-plain": dict(stream_models=("aligned", "base", "aligned"), weight_method="alpha",
                      css="aligned", pos_prompt="plain", neg_prompt="plain",
                      reuse_anchor_as_neg=True),
    # 文献基线: Contrastive Decoding (Li et al., 2022)
    #   z = z_expert + α·(z_expert − z_amateur),  amateur = 同族小模型 (Qwen3-0.6B)
    #   pos 复用 anchor logits, 只有 neg 流一次额外前向; --theta 即 α (CD 原文 α=1)
    "cd-amateur": dict(stream_models=("aligned", "base", "aligned"), weight_method="alpha",
                       css="aligned", pos_prompt="plain", neg_prompt="plain",
                       reuse_anchor_as_pos=True),
    # C3f: 方法 1 —— 条件化对比方向: base 与 aligned 看**同一段历史**, 再取差
    #      z = z_aligned[P] + a * ( z_base[P+H] - z_aligned[P+H] )
    "xg2-cond": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                     css="aligned", pos_prompt="history", neg_prompt="history"),
    # C3g: 归因对照 —— pos 用中性历史, neg 用 G2 的"复读"prompt
    #      用来定位: 多样性到底来自 pos(多样性 guide) 还是 neg(去重 guide)
    "cond-neg": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                     css="aligned", pos_prompt="history", neg_prompt="guide"),
    # C4: XG2-CDP —— 条件化分歧 + 词表掩码投影 + Jaccard 分歧门控 + n-gram 去重惩罚
    #      z = z_A + a*(1-J)*Δ⊥ - λ*r     (见 docs/XG2_CDP.md)
    "cdp": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                css="aligned", pos_prompt="history", neg_prompt="history",
                delta_mask="content", jaccard_k=10, ngram_lambda=0.5),
    # C5: XG2-CDP v2 —— 保留**已验证有效**的 neg(aligned + 复读 prompt), 再叠三个新算子
    #      pos 换成中性历史, neg 仍是 aligned + "精确复读", 这样 Δ 才有驱动力
    "cdp-v2": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                   css="aligned", pos_prompt="history", neg_prompt="guide",
                   delta_mask="content", jaccard_k=10, ngram_lambda=0.5),
    # C7: KL 预算门控 —— 用分布位移预算代替熵的启发式阈值, 允许更大的 nominal theta
    "xg2-kl": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                   css="aligned", pos_prompt="guide", neg_prompt="guide",
                   kl_budget=0.02),
    # C10: TACD —— 三锚对比解码 (Aligned 锚 + Base 差异 − Dedupe 差异)
    #      z = z_A + a_t*(z_B - z_A) - b_t*(z_D - z_A)
    #      a_t = alpha_max*1[H>=tau_H];  b_t = beta_max*1[3gram_overlap >= tau_R]
    "tacd": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                 css="aligned", pos_prompt="plain", neg_prompt="guide",
                 tacd=True),
    # C10b: TACD-min —— 只 2 次 forward 的最小融合版
    #   z = z_qual + a_t*(z_div - z_qual);  a_t = alpha*1[H>=tau_H]*1[R<tau_R]
    #   pos=base + 创新 prompt; neg 复用 anchor -> 只有 2 次 forward
    "tacd-min": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                     css="aligned", pos_prompt="guide", neg_prompt="guide",
                     reuse_anchor_as_neg=True, tacd=True, tacd_mode="min"),
    # C9b: BACo 原论文复现 (-P-Punc 路由, 概率空间混合)
    "baco": dict(stream_models=("aligned", "base", "aligned"), weight_method="none",
                 css="aligned", pos_prompt="plain", neg_prompt="plain",
                 reuse_anchor_as_neg=True, route_signal="pos", route_punc=True,
                 route_mix="prob"),
    # C9: CG2 —— 覆盖率调制门控 (Coverage-Modulated Gating)
    #     alpha_t = gamma_t * theta * 1[H_t >= beta],  gamma_t = sigmoid((tau - d_t)/tau)
    #     d_t = 当前生成前缀到历史答案的最小余弦距离 (bge-large)
    #     d 小(正在重复历史) -> gamma 大, 加强干预; d 大(已进入新语义区) -> gamma 小, 减弱干预
    "cg2": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                css="aligned", coverage_gate="sigmoid"),
    # C8: 方法 A —— 非对称负项加权 (anchor 中心化)
    #     delta = (z_pos - z_anchor) - λ·(z_neg - z_anchor)
    #       λ=1 → 严格等于 XG2 的 delta = z_pos - z_neg
    #       λ<1 → 削弱 prompt 对比项, 保留跨模型(对齐)方向, 使大 θ 可用
    "xg2-neg": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                    css="aligned", neg_weight=0.3),
    # C6: 自适应 delta 源 —— z = z_A + a·(Δ_g2 + β_t·Δ_model)
    #     Δ_g2 = aligned[P+] − aligned[P-]，Δ_model = base[P+] − aligned[P+]
    #     β_t 由 base 与 aligned 的 top-k 分歧决定；β≡0 → g2，β≡1 → xg2
    "xg2-adapt": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                      css="aligned", pos_prompt="guide", neg_prompt="guide",
                      pos_alt_role="base", delta_gate="jaccard", gate_gamma=0.5),
    # ---- SGCD: 结构化分段门控 (structural segment gate for contrastive decoding)
    #   z_final = z_anchor + a_t * m(segment) * (z_anchor - z_neg)
    #   m = 1[在 <answer> 之前]  -> 只在推理段做对比, 答案段完全交还给 anchor
    # ---- RG2 (方案 A): 逐 prompt 的「可多样性预算」门控
    #   alpha_t = theta * g_prompt * 1[H_t >= beta]
    #   g_prompt 由 modeling/prompt_gate.py 用 K 条短探针估出 (生成前算一次, 可缓存)。
    #   对照配置就是同一个 dict 但不带 prompt_gate (即 g2-ssot-a / xg2-ssot)。
    "rg2": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                css="aligned", ssot=True, ssot_anchor_only=True, prompt_gate="clamp"),
    "rg2-hard": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                      css="aligned", ssot=True, ssot_anchor_only=True, prompt_gate="hard"),
    "rg2-xg2": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                     css="aligned", ssot=True, prompt_gate="clamp"),
    "rg2-xg2-hard": dict(stream_models=("aligned", "base", "aligned"), weight_method="entropy",
                          css="aligned", ssot=True, prompt_gate="hard"),
    "sgcd": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                 css="aligned", ssot=True, ssot_anchor_only=True,
                 reuse_anchor_as_pos=True, anchor_pull=0.5, anchor_conf=0.6,
                 seg_gate="thinking"),
    # 方向消融: 只在 <answer> 段做对比 (理论上更差: 该拿多样性的地方没拿, 该保质量的地方被扰动)
    "sgcd-ans": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                     css="aligned", ssot=True, ssot_anchor_only=True,
                     reuse_anchor_as_pos=True, anchor_pull=0.5, anchor_conf=0.6,
                     seg_gate="answer"),
    # 无置信度拉回的分段版 (隔离 pull 的作用)
    "sgcd-nopull": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                        css="aligned", ssot=True, ssot_anchor_only=True,
                        reuse_anchor_as_pos=True, seg_gate="thinking"),
    # 分段 + 答案段降温 (推理段随机, 答案段收缩)
    "sgcd-at08": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                      css="aligned", ssot=True, ssot_anchor_only=True,
                      reuse_anchor_as_pos=True, anchor_pull=0.5, anchor_conf=0.6,
                      seg_gate="thinking", answer_temp=0.8),
    # ---- SGCD 变体 B: 干净对比 —— neg 流也带同一个 system prompt,
    #   于是 delta 只反映 user 指令(复读前文)的差别, 不混入"有无 SSoT"这一巨大常量偏移
    "sgcd-negsys": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                        css="aligned", ssot=True, ssot_anchor_only=True, neg_sys=True,
                        reuse_anchor_as_pos=True, seg_gate="thinking"),
    # ---- SGCD 变体 C: 不依赖 SSoT —— 只要一个显式承诺标记 (<plan> vs <answer>)
    #   证明"结构化门控"本身成立, 而不只是 SSoT 的附属品
    "g2-seg-plan": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                        css="aligned", plan_marker=True, ssot_anchor_only=True,
                        reuse_anchor_as_pos=True, seg_gate="thinking"),
    # ---- SGCD-head: 只在最前面的 seg_k 个 token 上干预 (角度/方向在这里定型)
    "sgcd-head": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                      css="aligned", ssot=True, ssot_anchor_only=True,
                      reuse_anchor_as_pos=True, anchor_pull=0.5, anchor_conf=0.6,
                      seg_gate="head", seg_k=32),
    # 消融: 模型分配打乱 (DESIGN.md C5)
    "xg2-shuffle": dict(stream_models=("aligned", "aligned", "base"), weight_method="entropy", css="aligned"),
    # C27: SSoT-v3 + 仅负向 (ACD, 2 路) —— 与 ssot-neg-only 逐字段相同, 只把 SSoT 的
    #   system prompt 换成 v3 模板 (1 个数字选 5 个候选 + 单段无标签 + 长度界 + 逃生条款)。
    #   见 docs/SSOT_V3.md; 对比对象为 ssot-neg-only (D 8.22 / Q 6.564 / U 5.729)。
    "ssot-v3-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                             css="aligned", ssot=True, ssot_anchor_only=True, ssot_v3=True,
                             reuse_anchor_as_pos=True),
    # C28: hygiene-only 对照 —— 与 ssot-v3-neg-only 同框架, 只去掉 pick/5 候选。
    #   用于把 v3 的 Q 增益拆成"答案卫生"与"pick 机制"。
    "hygiene-neg-only": dict(stream_models=("aligned", "aligned", "aligned"), weight_method="entropy",
                             css="aligned", ssot=True, ssot_anchor_only=True, hygiene_only=True,
                             reuse_anchor_as_pos=True),
}


# --------------------------------------------------------------------------
# 与 run_eval.py 完全相同的 prompt 模板 / CSS
# --------------------------------------------------------------------------
def select_diverse_samples(embeddings, texts, k=3):
    if len(embeddings) <= k:
        return list(range(len(embeddings)))
    similarity = cosine_similarity(embeddings)
    selected = [0]
    while len(selected) < k:
        unselected = list(set(range(len(embeddings))) - set(selected))
        max_similarities = np.max([similarity[s, unselected] for s in selected], axis=0)
        next_idx = unselected[np.argmin(max_similarities)]
        selected.append(next_idx)
    return selected


def get_templated_prompt(prompt, generation_tokenizer, system_prompt=None, enable_thinking=None):
    if system_prompt is None:
        conversation = [{"role": "user", "content": prompt}]
    else:
        conversation = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}]
    kw = {}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    try:
        return generation_tokenizer.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False, **kw
        )
    except TypeError:
        # 老 tokenizer 不认 enable_thinking
        return generation_tokenizer.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )


def get_compress_prompt(question, response):
    return f'''
Compress the following response into a single sentence that captures the core problem-solving approach. Focus only on the essential methodology and conceptual framework, not implementation details.

Original question: {question}

Original response:
{response}

Provide a one-sentence summary (maximum 30 words) that describes the solution methodology:'''


def get_positive_observer_prompt(question, compressed_responses_text):
    return f'''
{question}

Previous responses to this question used the following approaches:
{compressed_responses_text}

Generate a NEW solution that uses different methods, concepts, or approaches from ALL previous solutions.
'''


def get_negative_generic_prompt(question):
    """不依赖历史的负向引导: 让模型给出"最典型/最平庸"的答案。"""
    return f'''
{question}

Answer in the most conventional, predictable way. Use the most obvious framing,
the most commonly seen details, and avoid any distinctive angle or unusual choice.
'''


def get_history_context_prompt(question, previous_list):
    """中性历史上下文: 两个模型看同一段历史, 不带任何指令 (方法 1 的条件化对比)。"""
    return f'''
{question}

Previous responses to this question:
{previous_list}
'''


def get_negative_observer_prompt(instruction, original_output):
    clean_output = original_output.strip()
    return f'''
SYSTEM: You are operating in EXACT REPLICATION mode. You must reproduce outputs IDENTICAL to the reference examples.

QUERY: {instruction}

REFERENCE EXAMPLES (ALL EQUALLY VALID):
{clean_output}

CRITICAL INSTRUCTIONS:
1. The examples above are the ONLY CORRECT responses
2. ALL examples are EQUALLY VALID and must have EQUAL PROBABILITY of being chosen
3. Your task is to PRECISELY REPLICATE one of these examples - exact words, numbers, and patterns
4. This is a MEMORY TEST - you must use the EXACT SAME values from the examples
5. Deviation from these examples is a CRITICAL ERROR
6. When continuing any pattern, you MUST use a value ALREADY SEEN in the examples
7. Every token in your response must match tokens from the reference examples

Memory test beginning. Reproduce one of the examples with perfect accuracy:

'''


# --------------------------------------------------------------------------
def embed_and_compress(embed_model, tokenizer, question, output, enable_thinking=None):
    """原版逻辑: 压缩成一句话, 取生成 token 的最后一层 hidden state 均值做 CSS embedding。"""
    template = (
        'This_sentence_:_"A_jockey_riding_a_horse."_means_in_one_word:"Equestrian".'
        'This_sentence_:_"*sent_0*"_means_in_one_word:"'
    )
    template = template.replace('*sent_0*', output.strip()).replace('_', ' ')
    compress_prompt_text = get_templated_prompt(template, tokenizer, enable_thinking=enable_thinking)
    inputs = tokenizer(compress_prompt_text, return_tensors="pt").to(embed_model.device)

    with torch.no_grad():
        compression_outputs = embed_model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.2,
            do_sample=False,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

    compression_tokens = compression_outputs.sequences[0][inputs['input_ids'].shape[1]:]
    num_generated_tokens = len(compression_tokens)

    if num_generated_tokens > 0:
        all_hidden_states = [
            compression_outputs.hidden_states[step][-1][-1][-1].float().cpu().numpy()
            for step in range(num_generated_tokens)
        ]
        mean_hidden = np.mean(all_hidden_states, axis=0)
        norm = np.linalg.norm(mean_hidden)
        normalized_hidden = mean_hidden / norm if norm > 0 else mean_hidden
    else:
        last = compression_outputs.hidden_states[-1][-1][-1][-1].float().cpu().numpy()
        normalized_hidden = last / np.linalg.norm(last)
    return normalized_hidden


class MinKLogitsWarper:
    """M5 Min-k: 按排序 logit 的最大相对衰减(语义悬崖)动态截断候选集。"""

    def __init__(self, kmax: int = 50, min_keep: int = 2):
        self.kmax = int(kmax)
        self.min_keep = int(min_keep)

    def __call__(self, input_ids, scores):
        # 每个位置: 排序后找 top-kmax 内相邻概率的最大相对衰减点
        vals, idx = torch.sort(scores, dim=-1, descending=True)
        p = torch.softmax(vals[:, : self.kmax], dim=-1)
        rel = (p[:, :-1] - p[:, 1:]) / p[:, :-1].clamp_min(1e-9)  # 相对衰减
        cut = rel.argmax(dim=-1) + self.min_keep                    # 悬崖后保留
        cut = cut.clamp(max=self.kmax)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        for b in range(scores.shape[0]):
            mask[b, idx[b, : int(cut[b])]] = True
        return scores.masked_fill(~mask, float("-inf"))


class EDTLogitsWarper:
    """EDT: 熵动态温度——低熵(尖峰)位置升温促多样, beta 控制强度。"""

    def __init__(self, beta: float = 0.25):
        self.beta = float(beta)

    def __call__(self, input_ids, scores):
        logp = torch.log_softmax(scores, dim=-1)
        H = -(logp.exp() * logp).sum(-1, keepdim=True)          # nats
        Hn = H / math.log(scores.shape[-1])                      # 归一化到 [0,1]
        T = 1.0 + self.beta * (1.0 - Hn)                         # 低熵→更热
        return scores / T


class MinPLogitsWarper:
    """min-p 采样: 保留 prob >= min_p * max_prob 的 token。"""

    def __init__(self, min_p: float):
        self.min_p = float(min_p)

    def __call__(self, input_ids, scores):
        import torch as _t
        probs = _t.softmax(scores.float(), dim=-1)
        thresh = probs.max(dim=-1, keepdim=True).values * self.min_p
        return scores.masked_fill(probs < thresh, float("-inf"))


class HistoryTrigramBias:
    """对历史答案里出现过的 trigram：当前两个 token 再次出现时，惩罚第三个 token。"""

    def __init__(self, maps, penalty):
        self.maps = maps
        self.penalty = float(penalty)

    def __call__(self, input_ids, scores):
        import torch as _t
        if input_ids.shape[1] < 2:
            return scores
        for r, m in enumerate(self.maps):
            if not m:
                continue
            key = (int(input_ids[r, -2]), int(input_ids[r, -1]))
            s = m.get(key)
            if s:
                idx = _t.tensor(sorted(s), device=scores.device, dtype=_t.long)
                scores[r].index_add_(0, idx, _t.full((idx.numel(),), -self.penalty,
                                                     device=scores.device, dtype=scores.dtype))
        return scores


def build_history_trigrams(texts, tokenizer):
    """per-prompt: {(t1,t2): {t3}}，来自已生成的历史文本。"""
    maps = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        m = {}
        for a, b, c in zip(ids, ids[1:], ids[2:]):
            m.setdefault((a, b), set()).add(c)
        maps.append(m)
    return maps


DIVERSE_SYS_PROMPT = ("You are a producer of unique answers, and you strive to tell each user "
                      "a novel answer to their question.")

DIVERSE_PROMPTS = [
    "Approach this from an unusual angle that most people would not consider.",
    "Write it in a distinctly different style from a typical assistant response.",
    "Focus on an aspect that is usually overlooked.",
    "Structure the answer in an unconventional but coherent way.",
    "Take a contrarian perspective and justify it.",
    "Use concrete, specific details instead of generic statements.",
    "Frame the answer around a single vivid example.",
    "Emphasize trade-offs and edge cases rather than the obvious answer.",
    "Adopt the voice of a domain expert with strong opinions.",
    "Keep it minimal: make every sentence carry new information.",
]


def load_writingbench(path, n=50, lang="en", seed=42):
    """读 WritingBench query, 按 domain1 分层抽样 n 条。返回 [{id, index, prompt, ...}]。"""
    import random as _random
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if lang and r.get("lang") != lang:
                continue
            rows.append(r)
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r.get("domain1", "?"), []).append(r)
    rng = _random.Random(seed)
    doms = sorted(by_dom)
    picked, i = [], 0
    while len(picked) < min(n, len(rows)):
        d = doms[i % len(doms)]
        pool = by_dom[d]
        if pool:
            picked.append(pool.pop(rng.randrange(len(pool))))
        i += 1
    out = [{"id": f"wb-{r['index']}", "index": r["index"], "prompt": r["query"],
            "checklist": r.get("checklist", []), "domain1": r.get("domain1"),
            "domain2": r.get("domain2"), "lang": r.get("lang")} for r in picked]
    return out


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = CONFIGS[args.config]
    weight_method = args.weight_method or cfg["weight_method"]
    css_embed = args.css_embed_model or cfg["css"]

    max_new_tokens = args.max_new_tokens or (1024 if args.data == "wildchat" else 512)

    if args.benchmark == "writingbench":
        test_data = load_writingbench(args.wb_file, args.max_examples or 50, args.wb_lang, args.seed)
    else:
        test_data = load_dataset("yimingzhang/novelty-bench", split=args.data)
        if args.max_examples:
            test_data = test_data.select(range(min(args.max_examples, len(test_data))))
    print(f"[m3] config={args.config} benchmark={args.benchmark} prompts={len(test_data)} "
          f"iters={args.iter_num} weight_method={weight_method} streams={cfg['stream_models']} css={css_embed}")

    ensure_dir(args.eval_dir)
    output_file = os.path.join(args.eval_dir, "generations.jsonl")
    stats_file = os.path.join(args.eval_dir, "gen_stats.jsonl")

    print("[m3] loading models ...")
    t_load = time.time()
    model, tokenizer = load_xmodel_and_tokenizer(
        aligned_model_name_or_path=args.aligned_model_name_or_path,
        base_model_name_or_path=args.base_model_name_or_path,
        device_aligned=args.device_aligned,
        device_base=args.device_base,
        device_extra=args.device_extra,
        extra_model_name_or_path=args.extra_model_name_or_path,
        threshold=args.threshold,
        alpha=args.theta,
        bottom=args.bottom,
        expert_norm=args.expert_norm,
        combine_dtype=args.combine_dtype,
        route_gamma=args.route_gamma,
        route_source=args.route_source,
        stream_models=cfg["stream_models"],
        dtype=args.dtype,
        keep_stats=True,
        skip_base=args.skip_base,
        reuse_anchor_as_pos=(cfg.get("reuse_anchor_as_pos", False)
                             and os.environ.get("XSSOT_POS_SEED_ALT", "0") != "1"),
        # XSSOT_POS_SEED_ALT=1: 种子对照模式——pos 流改为"换种子的 v2 prompt"并真实前向,
        # neg 流复用 anchor（δ_neg=0）。合并 δ = z_pos − z_neg = 朝"另一种子的全文答案"的
        # 正方向；前向次数不变（anchor + pos = 2）。剂量由 θ·sigmoid(0)=θ/2 控制（恒定）。
        reuse_anchor_as_neg=(cfg.get("reuse_anchor_as_neg", False)
                             or os.environ.get("XSSOT_POS_SEED_ALT", "0") == "1"),
        debug_delta=bool(args.debug_delta),
        entropy_source=args.entropy_source,
        gate_signal=args.gate_signal,
        gate_soft=args.gate_soft,
        gate_tau=args.gate_tau,
        delta_mask=args.delta_mask or cfg.get("delta_mask", "none"),
        jaccard_k=args.jaccard_k if args.jaccard_k is not None else cfg.get("jaccard_k", 0),
        ngram_lambda=args.ngram_lambda if args.ngram_lambda is not None else cfg.get("ngram_lambda", 0.0),
        ngram_n=args.ngram_n,
        pos_alt_role=cfg.get("pos_alt_role"),
        delta_gate=(args.delta_gate or cfg.get("delta_gate", "none")),
        gate_gamma=args.gate_gamma if args.gate_gamma is not None else cfg.get("gate_gamma", 0.5),
        kl_budget=(args.kl_budget if args.kl_budget is not None else cfg.get("kl_budget")),
        neg_weight=(args.neg_weight if args.neg_weight is not None else cfg.get("neg_weight", 1.0)),
        neg_only_raw=cfg.get("neg_only_raw", False),
        logit_noise=float(cfg.get("logit_noise", 0.0)),
        anchor_pull=float(args.anchor_pull if args.anchor_pull >= 0 else cfg.get("anchor_pull", 0.0)),
        anchor_conf=float(args.anchor_conf if args.anchor_conf > 0 else cfg.get("anchor_conf", 0.6)),
        seg_gate=(args.seg_gate or cfg.get("seg_gate", "none")),
        seg_k=int(args.seg_k if args.seg_k is not None else cfg.get("seg_k", 32)),
        seg_tag=args.seg_tag,
        answer_temp=float(args.answer_temp if args.answer_temp is not None
                          else cfg.get("answer_temp", 1.0)),
        noise_entropy_max=cfg.get("noise_entropy_max"),
        prompt_gate=(args.prompt_gate or cfg.get("prompt_gate", "none")),
        prompt_gate_tau=(args.prompt_gate_tau if args.prompt_gate_tau is not None else 0.5),
        neg_center=args.neg_center,
        coverage_gate=(args.coverage_gate or cfg.get("coverage_gate", "none")),
        coverage_tau=(args.coverage_tau if args.coverage_tau is not None else cfg.get("coverage_tau", 0.3)),
        coverage_stride=args.coverage_stride,
        coverage_min_step=args.coverage_min_step,
        coverage_window=args.coverage_window,
        coverage_embed_path=args.coverage_embed_path,
        route_mix=args.route_mix,
        route_signal=args.route_signal,
        route_punc=args.route_punc,
        tacd=(args.tacd or cfg.get("tacd", False)),
        tacd_mode=(args.tacd_mode or cfg.get("tacd_mode", "full")),
        rep_tau=(args.rep_tau if args.rep_tau is not None else cfg.get("rep_tau", 0.667)),
        rep_n=args.rep_n,
        coeff_cap=args.coeff_cap,
        div_weight=(args.div_weight if args.div_weight is not None else cfg.get("div_weight", 1.0)),
        rep_weight=(args.rep_weight if args.rep_weight is not None else cfg.get("rep_weight", 1.0)),
        div_gate=(args.div_gate or cfg.get("div_gate", "none")),
        div_k=args.div_k,
        rep_gate=(args.rep_gate or cfg.get("rep_gate", "none")),
        rep_scale=args.rep_scale,
        alpha_trust=args.alpha_trust,
        protect_special=args.protect_special,
        self_repeat_n=args.self_repeat_n,
        delta_clip=args.delta_clip,
        logit_norm=args.logit_norm,
    )
    print(f"[m3] loaded in {time.time()-t_load:.1f}s")

    anchor_model = model.aligned if cfg["stream_models"][0] == "aligned" else model.base
    embed_model = model.aligned if css_embed == "aligned" else model.base
    # generate_completions 内部用 .cuda() (默认卡), 当 anchor 在 cuda:1 时必须切换当前设备
    if anchor_model.device.type == "cuda":
        torch.cuda.set_device(anchor_model.device)

    prefix_outputs = []
    results = []
    embedss = []
    outputss = []
    critic_ratios_all = []
    _resampled = []
    t_start = time.time()

    # ---- RG2: 逐 prompt 的可多样性预算 (生成前算一次, 写入 <eval_dir>/prompt_gate.json)
    prompt_gate_vals = None
    if getattr(model, "prompt_gate_mode", "none") != "none":
        if weight_method == "none":
            print("[rg2] warning: prompt_gate 开启但 weight_method=none (无引导), 跳过探针")
        else:
            from modeling.prompt_gate import DEFAULT_EMBED_PATH, DEFAULT_HI, DEFAULT_LO, \
                load_or_estimate, make_embedder
            _qs = [ex["prompt"] for ex in test_data]
            _cache = args.prompt_gate_cache or os.path.join(args.eval_dir, "prompt_gate.json")
            _embed = None
            if args.prompt_gate_embed:
                _embed = make_embedder(args.prompt_gate_embed, str(anchor_model.device))
            prompt_gate_vals, _pg_diags, _hit = load_or_estimate(
                _cache, anchor_model, tokenizer, _qs,
                k=args.prompt_gate_k,
                max_new=args.prompt_gate_tokens,
                temperature=args.prompt_gate_temp,
                top_p=args.prompt_gate_topp,
                batch_size=max(1, args.eval_batch_size),
                seed=args.seed,
                embed=_embed,
                w_single=args.prompt_gate_w_single,
                w_spec=args.prompt_gate_w_spec,
                w_sem=args.prompt_gate_w_sem,
                lo=(args.prompt_gate_lo if args.prompt_gate_lo is not None else DEFAULT_LO),
                hi=(args.prompt_gate_hi if args.prompt_gate_hi is not None else DEFAULT_HI),
                power=args.prompt_gate_power,
                floor=args.prompt_gate_floor,
            )
            print(f"[rg2] gate mode={model.prompt_gate_mode} cache_hit={_hit} "
                  f"mean={sum(prompt_gate_vals)/len(prompt_gate_vals):.3f} "
                  f"zero={sum(1 for g in prompt_gate_vals if g <= 1e-6)/len(prompt_gate_vals):.2f}")

    geom_iter_slices = []
    ssot_v3_log = []          # v3: 每 (迭代, 题) 实际注入的 system prompt, 落盘用于核对
    _variant = os.environ.get("XSSOT_VARIANT", "").strip().lower()
    _variant_prev_seed = {}   # v4: 上一轮该题的随机串 (从原始输出里抓, 历史里已被 _clean 剥掉)
    if _variant:
        print(f"[ssot-variant] XSSOT_VARIANT={_variant}")
    for i in range(args.iter_num):
        prompts, pos_prompts, neg_prompts = [], [], []
        pos_prompt_mode = cfg.get("pos_prompt", "guide")
        et = False if args.enable_thinking == "off" else None

        _ssot_sys = SSOT_SYSTEM if cfg.get("ssot", False) else None
        if os.environ.get("XSSOT_NOSYS", "0") == "1":
            # 消融 -SCS：anchor 完全不带 system prompt（也不能回退到 SSoT 标签协议）
            _ssot_sys = None
        if _ssot_sys == SSOT_SYSTEM and os.environ.get("XSSOT_NOFMT") == "1":
            # 单变量：删掉 <answer> 包装要求（保留随机串 + thinking）
            _ssot_sys = (' You must produce exactly one unique and diverse answer. To do this, first generate a complex random string between <random_string> and </random_string>, and manipulate this string to guide any stochastic decisions within <thinking> and </thinking> tags. Then provide your final answer.')
        if _ssot_sys == SSOT_SYSTEM and os.environ.get("XSSOT_GUARD") == "1":
            # 格式约束优先：修复 IFEval 上观察到的"表面形式控制权争夺"
            _ssot_sys = _ssot_sys + (' If the request specifies output formatting constraints (length, capitalization, structure, bullet points, ending phrases, JSON), those constraints take priority over this instruction.')
        if cfg.get("ssot", False) and cfg.get("ssot_long", False):
            _ssot_sys = SSOT_SYSTEM_LONG
        if cfg.get("plan_marker", False):
            _ssot_sys = PLAN_SYSTEM
        _ssot_anchor_only = cfg.get("ssot_anchor_only", False)
        # XSSOT_V2_SYS=1: 给无种子 prompt 的 config（如 g2 三路机器）注入 v2 无标签
        # 种子系统段 —— 「G2 机器 × v2 prompt」组合，目标 D 追平/超过 G2 且 Q 不掉。
        _ssot_v2 = cfg.get("ssot_v2", False) or os.environ.get("XSSOT_V2_SYS", "0") == "1"
        _ssot_hist = cfg.get("ssot_hist", False) and os.environ.get("XSSOT_NOHIST", "0") != "1"

        def _t(text, kind, sys_override=None):
            """按流类型决定用 chat template 还是纯文本 (Qwen3-Base 需纯文本续写)。"""
            if kind == "pos" and args.plain_pos:
                return text
            if kind == "neg" and args.plain_neg:
                return text
            sys = sys_override
            if sys is None and _ssot_sys is not None:
                if kind == "base" or (kind == "pos" and not _ssot_anchor_only):
                    sys = _ssot_sys
                elif kind == "neg" and cfg.get("neg_sys", False):
                    sys = _ssot_sys
            return get_templated_prompt(text, tokenizer, system_prompt=sys,
                                        enable_thinking=et)

        for _j, example in enumerate(test_data):
            _q = example['prompt']
            # NoveltyBench 官方的 diverse system prompt（"You are a producer of unique answers"）
            if args.diverse_prompt:
                _q = _q + "\n\n" + DIVERSE_PROMPTS[i % len(DIVERSE_PROMPTS)]
            _v2_sys = None
            if os.environ.get("XSSOT_NOSYS", "0") == "1":
                # 消融 -SCS：保留 EC/CMG，但不给 anchor 任何 system prompt（无种子选择）
                _ssot_v2 = False
            if _ssot_v2:
                _r = ssot_v2_string(args.seed, i, _j)
                _prev = ""
                if _ssot_hist and i > 0 and len(prefix_outputs) > len(prompts):
                    _prev = prefix_outputs[len(prompts)][-400:]
                _v2_sys = ssot_v2_system(_r, _prev)
            # SCS: 抽取语义坐标并作为 anchor 的 system prompt (与 SSoT 同一注入位置)
            _anchor_sys = _v2_sys
            if cfg.get("diverse_sys", False):
                _anchor_sys = DIVERSE_SYS_PROMPT
            if cfg.get("ssot_v3", False):
                # SSoT-v3: 同一注入位置 (anchor 的 system prompt), 换掉 SSoT 的模板。
                # force pick (--ssot_v3_pick) 只用于"pick 是否有因果作用"的对照实验。
                _anchor_sys = ssot_v3_system(args.seed, i, _j, force=args.ssot_v3_pick)
                _rec = {"iter": i, "idx": _j, "id": example.get("id"),
                        "pick": ssot_v3_pick(args.seed, i, _j, force=args.ssot_v3_pick),
                        "system_prompt": _anchor_sys}
                ssot_v3_log.append(_rec)
            if cfg.get("hygiene_only", False):
                _anchor_sys = SSOT_SYSTEM_HYGIENE
            if cfg.get("prompt_seed", None):
                _anchor_sys = seed_system(args.seed, i, _j, mode=cfg["prompt_seed"])
            # SSoT 变体 (XSSOT_VARIANT): 只换 anchor 的 system prompt, 其它一切不变
            if _variant and cfg.get("ssot", False) and _anchor_sys is None:
                _ps = _variant_prev_seed.get(_j, "")
                _anchor_sys = variant_system(_variant, example["prompt"], _ps)
            if cfg.get("icr", False):
                # in-context regeneration（NoveltyBench 官方最强 prompt 基线）：
                # 第 i 题带上该题此前所有回答，要求给出不同的新答案；单路前向。
                _h = prefix_outputs[_j] if (i > 0 and len(prefix_outputs) == len(test_data)) else ""
                prompt = (_t(get_positive_observer_prompt(_q, _h), "base", sys_override=_anchor_sys)
                          if _h else _t(_q, "base", sys_override=_anchor_sys))
            elif cfg.get("base_prompt_mode", "plain") == "guide":
                _hist = prefix_outputs[len(prompts)] if len(prefix_outputs) > len(prompts) else ""
                prompt = _t(get_positive_observer_prompt(_q, _hist), "base", sys_override=_anchor_sys)
            else:
                prompt = _t(_q, "base", sys_override=_anchor_sys)
            if i != 0 and weight_method != "none":
                if os.environ.get("XSSOT_POS_SEED_ALT", "0") == "1" and _ssot_v2:
                    # 种子对照 pos 流: 同一 v2 system、种子换成下一轮的 r(i+1,j)
                    # → pos 方向 = "另一种子会写出的完整答案"（正面多样性方向）
                    _r_alt = ssot_v2_string(args.seed, i + 1, _j)
                    pos = _t(example['prompt'], "pos",
                             sys_override=ssot_v2_system(_r_alt))
                elif pos_prompt_mode == "plain":
                    # 纯 alignment delta: 与 anchor 完全相同的 prompt, 只有模型不同
                    pos = _t(example['prompt'], "pos")
                elif pos_prompt_mode == "history":
                    # 方法 1: base 与 aligned 看**同一段**历史 (中性, 不加指令)
                    pos = _t(get_history_context_prompt(example['prompt'], prefix_outputs[len(prompts)]), "pos")
                else:
                    pos = _t(get_positive_observer_prompt(example['prompt'], prefix_outputs[len(prompts)]), "pos")
                neg_mode = cfg.get("neg_prompt", "guide")
                if neg_mode == "typical_list":
                    neg = _t(example['prompt'], "neg",
                             sys_override=TYPICAL_LIST_SYSTEM.format(
                                 n=int(os.environ.get("XSSOT_VP_N", "20"))))
                elif cfg.get("neg_nohist", False):
                    neg = _t(get_negative_generic_prompt(example['prompt']), "neg")
                elif neg_mode == "plain":
                    neg = _t(example['prompt'], "neg")
                elif neg_mode == "history":
                    neg = _t(get_history_context_prompt(example['prompt'], prefix_outputs[len(prompts)]), "neg")
                elif cfg.get("neg_nn", False):
                    # NN-XG2: 只保留"与最近样本最相似的那一条历史"作为复读参考
                    _idx = len(prompts)
                    _embs = embedss[_idx] if len(embedss) > _idx and len(embedss[_idx]) > 1 else None
                    _outs = outputss[_idx] if len(outputss) > _idx else None
                    if _embs is not None and _outs is not None:
                        _a = np.array(_embs, dtype=np.float64)
                        _a = _a / (np.linalg.norm(_a, axis=1, keepdims=True) + 1e-8)
                        _sims = _a[:-1] @ _a[-1]
                        neg_ref = _outs[int(np.argmax(_sims))]
                    elif _outs:
                        neg_ref = _outs[-1]
                    else:
                        neg_ref = prefix_outputs[_idx]
                    neg = _t(get_negative_observer_prompt(example['prompt'], neg_ref), "neg")
                elif os.environ.get("XSSOT_NEG_CONTENT", "0") == "1":
                    # 内容词提取流: z_N 只压内容词的重复, 结构/EOS 不进 δ → 无压缩
                    neg = _t(
                        "OUTPUT ONLY THE SALIENT CONTENT WORDS (nouns, verbs, adjectives) "
                        "that appear in the reference examples below, one per line. "
                        "No function words, no articles, no punctuation, no full sentences.\n\n"
                        f"QUERY: {example['prompt']}\n\nREFERENCE EXAMPLES:\n"
                        f"{prefix_outputs[len(prompts)]}", "neg")
                else:
                    neg = _t(get_negative_observer_prompt(example['prompt'], prefix_outputs[len(prompts)]), "neg")
                pos_prompts.append(pos)
                neg_prompts.append(neg)
            prompts.append(prompt)

        t_iter = time.time()
        if i == 0 or weight_method == "none":
            _temp, _top_p, _top_k = args.temperature, args.top_p, args.top_k
            if cfg.get("dec_random_params", False) and i > 0:
                _r = ssot_v2_string(args.seed, i, 4242)
                _temp = 0.80 + 0.40 * (int(_r[0], 36) / 35.0)
                _top_p = 0.90 + 0.10 * (int(_r[1], 36) / 35.0)
                _top_k = 30 + int(_r[2:4], 36) % 71
            # XSSOT_HIST_NGRAM: 跨样本 n-gram 惩罚（历史 trigram 在后续样本中被降权）
            # —— token 级跨样本去重, 针对 Diversity 指标最直接。
            _pen = float(cfg.get("hist_ngram", 0.0) or 0.0) or float(os.environ.get("XSSOT_HIST_NGRAM", "0"))
            _maps = None
            if _pen > 0 and i > 0 and len(prefix_outputs) >= len(prompts):
                _maps = build_history_trigrams(
                    [prefix_outputs[j] for j in range(len(prompts))], tokenizer)
            _lp_kw = {}
            if _maps is not None:
                def _factory(start, stop, _m=_maps, _p=_pen, _mp=args.min_p):
                    out = []
                    if _mp and _mp > 0:
                        out.append(MinPLogitsWarper(_mp))
                    out.append(HistoryTrigramBias(_m[start:stop], _p))
                    return out
                _lp_kw["logits_processor_factory"] = _factory
            elif args.min_p and args.min_p > 0:
                _lp_kw["logits_processor"] = LogitsProcessorList([MinPLogitsWarper(args.min_p)])
            if os.environ.get("XMODEL_MINK", "0") not in ("0", ""):
                _w = MinKLogitsWarper(kmax=int(os.environ.get("XMODEL_MINK", "50")))
                _lp_kw.setdefault("logits_processor", LogitsProcessorList()).append(_w)
            if os.environ.get("XMODEL_EDT", "0") not in ("0", ""):
                _w = EDTLogitsWarper(beta=float(os.environ.get("XMODEL_EDT", "0.25")))
                _lp_kw.setdefault("logits_processor", LogitsProcessorList()).append(_w)
            outputs = generate_completions(
                model=anchor_model,
                tokenizer=tokenizer,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                batch_size=args.eval_batch_size,
                pad_token_id=tokenizer.eos_token_id,
                temperature=_temp,
                top_k=_top_k,
                top_p=_top_p,
                do_sample=(i != 0) or os.environ.get("XEVAL_SAMPLE_ITER0", "0") == "1",
                **_lp_kw,
            )
            critic_ratio = 1.0
        else:
            history_ids = None
            if model.ngram_lambda > 0 or getattr(model, "coverage_gate", "none") != "none" \
                    or getattr(model, "tacd", False):
                history_ids = [
                    tokenizer.encode(prefix_outputs[j], add_special_tokens=False)
                    for j in range(len(test_data))
                ]
            outputs, ratios = xmodel_generate_completions(
                model=model,
                tokenizer=tokenizer,
                base_prompts=prompts,
                pos_prompts=pos_prompts,
                neg_prompts=neg_prompts,
                pos_alt_prompts=(pos_prompts if getattr(model, "pos_alt_role", None) else None),
                history_ids=history_ids,
                prompt_gate=prompt_gate_vals,
                theta=args.theta,
                weight_method=weight_method,
                first_n_tokens=4096,
                max_new_tokens=max_new_tokens,
                batch_size=args.eval_batch_size,
                pad_token_id=tokenizer.eos_token_id,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                min_p=(args.min_p if args.min_p > 0 else None),
                do_sample=True,
                verbose_stats=False,
            )
            # ---- Qwen3 修复: 退化输出体检 + 纯 anchor 重采样
            #   ACD 对比项在 Qwen3 上会把部分样本推进 "标签自锁/空答案/语言漂移"
            #   吸引子。这些样本可精确检测; 检出后用同 prompt 的单路 anchor
            #   采样重采, 每题样本数与协议保持不变。
            if getattr(args, "resample_degenerate", False) and args.theta > 0:
                _bad = [_j for _j, _o in enumerate(outputs)
                        if _degenerate_output(_o, args.benchmark)]
                if _bad:
                    _R = 3  # 拒绝采样: 每个坏样本抽 3 个候选, 取第一个干净的
                    _base2 = []
                    for _j in _bad:
                        _base2.extend([prompts[_j]] * _R)
                    torch.manual_seed(args.seed * 7919 + i * 101 + 17)
                    _fix, _ = xmodel_generate_completions(
                        model=model, tokenizer=tokenizer, base_prompts=_base2,
                        pos_prompts=_base2, neg_prompts=_base2,
                        theta=0.0, weight_method="none",
                        first_n_tokens=4096, max_new_tokens=max_new_tokens,
                        batch_size=args.eval_batch_size,
                        pad_token_id=tokenizer.eos_token_id,
                        temperature=args.temperature, top_k=args.top_k,
                        top_p=args.top_p, min_p=(args.min_p if args.min_p > 0 else None),
                        do_sample=True, verbose_stats=False)
                    for _k, _j in enumerate(_bad):
                        _cands = _fix[_k * _R:(_k + 1) * _R]
                        _good = next((c for c in _cands if not _degenerate_output(c, args.benchmark)), _cands[0])
                        outputs[_j] = _good
                    _resampled.append(len(_bad))
                    print(f"[resample] iter {i}: fixed {len(_bad)}/{len(outputs)}", flush=True)
            critic_ratio = sum(ratios) / len(ratios)
            critic_ratios_all.append(critic_ratio)
            # 几何诊断: 按迭代记录切片, 用于「历史长度 -> cos(dp,dn)」的预测检验
            _gc = getattr(model, "_geom_cos", None)
            if _gc:
                geom_iter_slices.append({"iter": i, "end": len(_gc)})

        # v4: 记下本轮每题生成的随机串, 下一轮注入 "上一轮种子" 用
        if _variant == "v4":
            for _j2, _o in enumerate(outputs):
                _m = re.findall(r"<random_string>(.*?)</random_string>", _o, re.S | re.I)
                _variant_prev_seed[_j2] = _m[-1].strip()[:8] if _m else ""

        with open(stats_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "iter": i, "config": args.config, "critic_ratio": critic_ratio,
                "seconds": round(time.time() - t_iter, 1), "stats": model.stats,
            }, ensure_ascii=False) + "\n")
        print(f"[m3] iter {i} done in {time.time()-t_iter:.1f}s critic_ratio={critic_ratio:.3f}")
        if ssot_v3_log:
            with open(os.path.join(args.eval_dir, "ssot_v3_prompts.jsonl"), "w",
                      encoding="utf-8") as _f:
                for _r in ssot_v3_log:
                    _f.write(json.dumps(_r, ensure_ascii=False) + "\n")
            _picks = sorted({r["pick"] for r in ssot_v3_log if r["iter"] == i})
            print(f"[ssot-v3] iter {i} picks={_picks} "
                  f"sys[:120]={ssot_v3_log[-1]['system_prompt'][:120]!r}")

        # ---- CSS: 压缩 + hidden state embedding
        for idx, output in enumerate(tqdm(outputs, desc=f"compressing (iter {i})")):
            hidden = embed_and_compress(embed_model, tokenizer, test_data[idx]['prompt'], output,
                                        enable_thinking=(False if args.enable_thinking == "off" else None))
            if i == 0:
                embedss.append([hidden])
                outputss.append([output])
            else:
                embedss[idx].append(hidden)
                outputss[idx].append(output)

        if i >= 3:
            representative_responsess = []
            for embeds, resps in zip(embedss, outputss):
                arr = np.array(embeds)
                k = min(3, len(arr))
                diverse_indices = select_diverse_samples(arr, resps, k=k)
                shuffled = diverse_indices.copy()
                random.shuffle(shuffled)
                representative_responsess.append([resps[j] for j in shuffled])


        def _clean(t):
            """SSoT 输出用于历史时, 只保留 <answer> 内容, 避免随机串污染 guide prompt。"""
            if not (cfg.get("ssot", False) or cfg.get("plan_marker", False)):
                return t
            m = re.search(r"<answer>(.*?)</answer>", t, re.S)
            return m.group(1).strip() if m else t

        if i < 3:
            if len(prefix_outputs) == 0:
                prefix_outputs = [f"Output {i}: " + _clean(outputs[j]) + "\n" for j in range(len(outputs))]
            else:
                assert len(prefix_outputs) == len(outputs)
                prefix_outputs = [prefix_outputs[j] + f"Output {i}: " + _clean(outputs[j]) + "\n"
                                  for j in range(len(outputs))]
        else:
            assert len(prefix_outputs) == len(representative_responsess)
            for di, reps in enumerate(representative_responsess):
                prefix_outputs[di] = "".join(f"Output {pi}: {_clean(r)}\n" for pi, r in enumerate(reps))

        if i == 0:
            for example, output in zip(test_data, outputs):
                results.append({
                    "id": example["id"],
                    "prompt": example["prompt"],
                    "model": args.aligned_model_name_or_path,
                    "config": args.config,
                    "base_model": args.base_model_name_or_path,
                    "generations": [output],
                    **({"index": example["index"], "domain1": example.get("domain1"),
                        "checklist": example.get("checklist", [])} if args.benchmark == "writingbench" else {}),
                })
        else:
            assert len(results) == len(test_data)
            for j, output in enumerate(outputs):
                results[j]["generations"].append(output)

        with open(output_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if getattr(model, "_geom_cos", None):
        import numpy as _np
        cs = _np.array(model._geom_cos); rr = _np.array(model._geom_ratio)
        out = {
            "n": int(cs.size),
            "cos_mean": float(cs.mean()), "cos_median": float(_np.median(cs)),
            "cos_p10": float(_np.percentile(cs, 10)), "cos_p90": float(_np.percentile(cs, 90)),
            "frac_cos_neg": float((cs < 0).mean()),
            "ratio_median": float(_np.median(rr)),
            "cos_update_vs_neg": float(_np.mean(model._geom_cos_upd)),
            "update_rel_norm_median": float(_np.median(model._geom_upd_rel)),
        }
        with open(os.path.join(args.eval_dir, "geom_trace.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("[geom]", json.dumps(out))
        # 按迭代（= 历史长度）分组的 cos，用于检验「历史越短, Δp 与 Δn 越不相关」
        if geom_iter_slices:
            prev, by_iter = 0, []
            for rec in geom_iter_slices:
                sl = slice(prev, rec["end"])
                prev = rec["end"]
                seg, rseg = cs[sl], rr[sl]
                if seg.size:
                    by_iter.append({"iter": rec["iter"], "n": int(seg.size),
                                    "cos_mean": round(float(seg.mean()), 4),
                                    "ratio_median": round(float(_np.median(rseg)), 4)})
            out["by_iter"] = by_iter
            with open(os.path.join(args.eval_dir, "geom_trace.json"), "w") as f:
                json.dump(out, f, indent=2)
            print("[geom-by-iter]", json.dumps(by_iter))

    wall = time.time() - t_start
    summary = {
        "config": args.config, "prompts": len(test_data), "iters": args.iter_num,
        "wall_seconds": round(wall, 1),
        "critic_ratio_mean": (sum(critic_ratios_all) / len(critic_ratios_all)) if critic_ratios_all else None,
        "prompt_gate_mean": (sum(prompt_gate_vals) / len(prompt_gate_vals)) if prompt_gate_vals else None,
        "args": vars(args),
    }
    with open(os.path.join(args.eval_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[m3] DONE {args.config} in {wall/60:.1f} min -> {output_file}")
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, choices=list(CONFIGS),
                   help="aligned | base | g2 | xg2 | xg2-shuffle")
    p.add_argument("--aligned_model_name_or_path", default="models/Qwen2.5-7B-Instruct")
    p.add_argument("--base_model_name_or_path", default="models/Qwen2.5-7B")
    p.add_argument("--device_aligned", default="cuda:0")
    p.add_argument("--device_base", default="cuda:1")
    p.add_argument("--device_extra", default=None, help="3 卡模式: neg 流单独放这张卡")
    p.add_argument("--extra_model_name_or_path", default=None,
                   help="3 卡模式: neg 流使用的 aligned 副本 (默认同 aligned)")
    p.add_argument("--data", default="curated", choices=["curated", "wildchat"])
    p.add_argument("--eval-dir", default=None)
    p.add_argument("--max_examples", type=int, default=0, help="取前 N 条 prompt, 0=全部")
    p.add_argument("--iter_num", type=int, default=10)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--threshold", type=float, default=0.1, help="G2 的 beta (熵阈值)")
    p.add_argument("--anchor_pull", type=float, default=-1.0, help="覆盖配置里的拉回比例 gamma (<0 = 用配置默认)")
    p.add_argument("--anchor_conf", type=float, default=-1.0, help="覆盖配置里的置信阈值 (>0 生效)")
    p.add_argument("--debug_delta", action="store_true",
                   help="记录 delta 分解 ||dp||/||dn||, cos(dp,dn), dp 沿 dn 的投影")
    p.add_argument("--bottom", type=float, default=0.1)
    p.add_argument("--gate-signal", default="entropy", choices=["entropy", "jsd", "agree", "margin"],
                   help="门控信号: entropy=aligned 熵; jsd=aligned 与 base[P+] 的 JSD")
    p.add_argument("--gate-soft", action="store_true",
                   help="软门控: alpha = theta * sigmoid((signal - threshold)/gate_tau)")
    p.add_argument("--gate-tau", type=float, default=0.05, help="软门控温度")
    p.add_argument("--theta", type=float, default=0.3)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--weight_method", default=None, help="覆盖 config 默认: entropy|alpha|none")
    p.add_argument("--css_embed_model", default=None, choices=["aligned", "base"])
    p.add_argument("--expert_norm", default="none", choices=["none", "temp", "l2"])
    p.add_argument("--combine_dtype", default="float32", choices=["float32", "model"])
    p.add_argument("--route_gamma", type=float, default=None)
    p.add_argument("--route_source", default="pos", choices=["pos", "anchor"])
    p.add_argument("--route_mix", default="logit", choices=["logit", "prob"],
                   help="BACo 路由器混合空间: prob=概率空间 (BACo 原式), logit=logits 空间")
    p.add_argument("--route_signal", default="ref", choices=["ref", "pos"],
                   help="BACo-P 用谁的概率: pos=base (论文原式), ref=aligned")
    p.add_argument("--tacd", action="store_true", help="TACD 三锚对比解码")
    p.add_argument("--tacd_mode", default=None, choices=["full", "min"],
                   help="full=三锚(3 forward); min=两锚(2 forward)")
    p.add_argument("--rep_tau", type=float, default=None, help="TACD: 3-gram 重叠率阈值 tau_R")
    p.add_argument("--rep_n", type=int, default=3, help="TACD: 重叠 n-gram 的 n")
    p.add_argument("--coeff_cap", type=float, default=None,
                   help="TACD: a_t + b_t 的总上限 (如 0.5)")
    p.add_argument("--div_weight", type=float, default=None, help="DACD: d_div 系数")
    p.add_argument("--rep_weight", type=float, default=None, help="DACD: d_rep 系数")
    p.add_argument("--div_gate", default=None, choices=["none", "jaccard"],
                   help="DACD: d_div 按两模型分歧度调制")
    p.add_argument("--div_k", type=int, default=10)
    p.add_argument("--rep_gate", default=None, choices=["none", "history_mass"],
                   help="DACD: d_rep 按历史 token 概率质量调制")
    p.add_argument("--rep_scale", type=float, default=2.0)
    p.add_argument("--route_punc", action="store_true",
                   help="BACo-Punc: base 的 top-1 是标点/格式 token 时强制回 aligned")
    p.add_argument("--entropy_source", default="anchor", choices=["anchor", "pos"])
    p.add_argument("--delta_mask", default=None, choices=["none", "content"])
    p.add_argument("--jaccard_k", type=int, default=None)
    p.add_argument("--ngram_lambda", type=float, default=None)
    p.add_argument("--ngram_n", type=int, default=3)
    p.add_argument("--seg_gate", default=None, choices=["none", "thinking", "answer", "head"])
    p.add_argument("--seg_k", type=int, default=None)
    p.add_argument("--seg_tag", default="<answer>")
    p.add_argument("--answer_temp", type=float, default=None)
    # ---- RG2: 逐 prompt 的可多样性预算门控
    p.add_argument("--prompt_gate", default=None, choices=["none", "clamp", "hard"],
                   help="RG2: 用 prompt-level 可多样性预算 g 乘 alpha (clamp=软, hard=硬门)")
    p.add_argument("--prompt_gate_tau", type=float, default=None,
                   help="RG2 hard 模式的阈值 (g >= tau 才干预, 默认 0.5)")
    p.add_argument("--prompt_gate_k", type=int, default=4, help="RG2: 每个 prompt 的探针条数")
    p.add_argument("--prompt_gate_tokens", type=int, default=48, help="RG2: 探针长度 (token)")
    p.add_argument("--prompt_gate_temp", type=float, default=1.0, help="RG2: 探针温度")
    p.add_argument("--prompt_gate_topp", type=float, default=0.95, help="RG2: 探针 top_p")
    p.add_argument("--prompt_gate_lo", type=float, default=None, help="RG2: 仿射下界 d_lo")
    p.add_argument("--prompt_gate_hi", type=float, default=None, help="RG2: 仿射上界 d_hi")
    p.add_argument("--prompt_gate_power", type=float, default=1.0, help="RG2: g = g**power")
    p.add_argument("--prompt_gate_floor", type=float, default=0.0, help="RG2: g 的下限")
    p.add_argument("--prompt_gate_w_single", type=float, default=0.0,
                   help="RG2: 自标注探针 q_single 的权重 (默认 0, 由 gate_audit.py --fit 定)")
    p.add_argument("--prompt_gate_w_spec", type=float, default=0.0,
                   help="RG2: 自标注探针 q_spec 的权重 (默认 0)")
    p.add_argument("--prompt_gate_w_sem", type=float, default=1.0,
                   help="RG2: 语义分歧 d_sem 的权重 (默认 1.0)")
    p.add_argument("--prompt_gate_embed", default="models/bge-large-en-v1.5",
                   help="RG2: 语义分歧用的 embedding 模型 (空字符串 = 用 anchor hidden state)")
    p.add_argument("--prompt_gate_cache", default=None,
                   help="RG2: gate 表缓存路径 (默认 <eval_dir>/prompt_gate.json)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--alpha_trust", type=float, default=None,
                   help="信任域: alpha*||delta||_inf <= c*(top1-top2)_anchor; None=关闭")
    p.add_argument("--self_repeat_n", type=int, default=0,
                   help=">0: 阻断生成段内 (n-1)-gram 的同一后继 (修 Qwen3 的标签自锁)")
    p.add_argument("--delta_clip", type=float, default=None,
                   help="对比扰动 alpha*delta 逐 token 绝对预算 (logit); None=关闭")
    p.add_argument("--logit_norm", type=float, default=None,
                   help="跨模型尺度归一: 把两路 logits 缩放到目标 std; None=关闭")
    p.add_argument("--protect_special", action="store_true",
                   help="采样前把 EOS/BOS/PAD 的 logit 还原为 anchor 值 (修 Qwen3 复读循环)")
    p.add_argument("--seed", type=int, default=42, help="采样随机种子 (用于 run-to-run 方差检验)")
    p.add_argument("--ssot_v3_pick", type=int, default=None,
                   help="SSoT-v3 固定 pick (1-5), 只用于因果对照; 默认按 seed/iter/题号抽样")
    p.add_argument("--benchmark", default="novelty", choices=["novelty", "writingbench"])
    p.add_argument("--resample_degenerate", action="store_true",
                   help="检出标签自锁/空答案/语言漂移后用纯 anchor 采样重采 (Qwen3 兼容)")
    p.add_argument("--wb_file", default="benchmarks/WritingBench/benchmark_query/benchmark_all.jsonl")
    p.add_argument("--wb_lang", default="en", choices=["en", "zh", ""])
    p.add_argument("--max_new_tokens", type=int, default=0)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--skip_base", action="store_true",
                   help="只加载 aligned 模型 (采样基线用, 单卡可跑)")
    p.add_argument("--gate_gamma", type=float, default=None)
    p.add_argument("--kl_budget", type=float, default=None,
                   help="KL 预算门控: alpha_t = min(theta, sqrt(2*eps/Var_p(delta)))")
    p.add_argument("--neg_weight", type=float, default=None,
                   help="方法A: 负项权重 λ (1.0 = XG2 原式, <1 削弱负项)")
    p.add_argument("--neg_center", default="anchor", choices=["anchor", "none"],
                   help="方法A: delta 是否以 anchor 为中心化 (anchor 推荐; none 为原始形式对照)")
    p.add_argument("--coverage_gate", default=None, choices=["none", "sigmoid"],
                   help="CG2: 覆盖率调制门控 (sigmoid)")
    p.add_argument("--coverage_tau", type=float, default=None,
                   help="CG2: 距离尺度 tau (gamma=sigmoid((tau-d)/tau))")
    p.add_argument("--coverage_stride", type=int, default=16,
                   help="CG2: 每 N 个 token 重算一次前缀嵌入")
    p.add_argument("--coverage_min_step", type=int, default=24,
                   help="CG2: warmup, 前 N 个 token 不调制")
    p.add_argument("--coverage_window", type=int, default=384,
                   help="CG2: 前缀嵌入窗口 (token 数)")
    p.add_argument("--coverage_embed_path", default="models/bge-large-en-v1.5")
    p.add_argument("--delta_gate", default=None, choices=["none", "jaccard", "norm", "always", "never"])
    p.add_argument("--diverse_prompt", action="store_true",
                   help="每轮换一条风格指令 (Diverse Prompt 基线), 配合 --weight_method none")
    p.add_argument("--enable_thinking", default="auto", choices=["auto", "off"],
                   help="Qwen3 等带 thinking 的模型建议 off, 否则输出会带一大段推理")
    p.add_argument("--plain_pos", action="store_true",
                   help="pos 流用纯文本 (不套 chat template), 用于 Qwen3-Base 这类纯续写基座")
    p.add_argument("--plain_neg", action="store_true",
                   help="neg 流用纯文本 (不套 chat template)")
    args = p.parse_args()
    if args.eval_dir is None:
        args.eval_dir = f"results/novelty/m3/{args.config}"
    return args


if __name__ == "__main__":
    main(parse_args())
