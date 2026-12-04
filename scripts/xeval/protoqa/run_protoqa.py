"""ProtoQA（980 题，dev）上的覆盖评测：aligned vs SSoT+ACD(margin)。

任务形态：无定论常识问题（"At what age is it OK for a child to walk home
from school by themselves"），人类答案被聚成若干 cluster。
指标：Max Answers@k = k 个样本覆盖了多少个**不同的人类答案簇**（越大越好）。

为什么用它：这是"答案集有限、可枚举、判分不需要 judge"的第二个多样性轴，
而且 DAST（arXiv 2609.33038）已在 Qwen2.5-7B 上报过同一个数据集。

判分：字符串归一化后与 cluster 内的 answerstring 匹配（数字型要求完全相等）。

用法:
  python run_protoqa.py --arm aligned --k 3 --out results/protoqa/aligned-k3
  python run_protoqa.py --arm ours --k 3 --gate_signal margin --out results/protoqa/margin-k3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from eval.xmodel_utils import load_xmodel_and_tokenizer, xmodel_generate_completions  # noqa: E402
from eval.ssot_variants import csp_system, extract_seed  # noqa: E402

SSOT_SYSTEM = (
    "You must produce exactly one unique and diverse answer. To do this, first generate "
    "a complex random string between <random_string> and </random_string>, and manipulate "
    "this string to guide any stochastic decisions within <thinking> and </thinking> tags. "
    "Then, provide your final answer, enclosed within <answer> and </answer> tags."
)
HEAD = ("Answer the following question with one short, specific phrase. "
        "Do not explain. Finish with \"The answer is <answer>\".")


def build(tok, q, system=None, enable_thinking=False):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": f"{HEAD}\n\nQuestion: {q}"}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"^(the answer is|answer:)\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,;:!?\"'()[]")
    s = re.sub(r"^(a|an|the)\s+", "", s)
    return s


def extract(text: str) -> str:
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S | re.I)
    if m:
        return m[-1].strip()
    m = re.findall(r"answer\s+is[:\s]*(.+)$", text, re.S | re.I)
    if m:
        return m[-1].split("\n")[0].strip()
    return text.strip().split("\n")[0]


def match_cluster(pred: str, cluster_strings) -> bool:
    p = norm(pred)
    if not p:
        return False
    for s in cluster_strings:
        s = norm(s)
        if not s:
            continue
        if p == s:
            return True
        # 纯数字用词边界匹配（容忍 "10 years old" 命中 "10"，但不让 "9" 命中 "1990"）
        if re.fullmatch(r"[\d.]+", s):
            if re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d.])", p):
                return True
            continue
        if re.fullmatch(r"[\d.]+", p):
            continue
        if len(p) >= 3 and len(s) >= 3 and (p in s or s in p):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/protoqa/val.parquet"))
    ap.add_argument("--arm", choices=["aligned", "ours"], required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0,
                    help="从第 offset 题开始取 limit 题（拆分并行；种子按全局 idx）")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--gate_signal", default="margin", choices=["entropy", "margin"])
    ap.add_argument("--gate_tau", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--history_k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aligned_model_name_or_path", default="models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--enable_thinking", choices=["auto", "off"], default="off")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.iloc[args.offset:args.offset + args.limit].reset_index(drop=True)
    os.makedirs(args.out, exist_ok=True)

    model, tok = load_xmodel_and_tokenizer(
        aligned_model_name_or_path=args.aligned_model_name_or_path,
        base_model_name_or_path=args.aligned_model_name_or_path,
        device_aligned="cuda:0", device_base="cuda:1",
        stream_models=("aligned", "aligned", "aligned"), skip_base=True,
        threshold=0.1, alpha=1.0, bottom=0.1,
        gate_signal=args.gate_signal,
        reuse_anchor_as_pos=(args.arm == "ours"),
        dtype="bfloat16", keep_stats=False,
    )
    torch.cuda.set_device(model.aligned.device)

    qs = [str(q) for q in df["question"]]
    clusters = []
    for ac in df["answer-clusters"]:
        if isinstance(ac, dict):
            clusters.append([list(map(str, c)) for c in ac["answers"]])
        else:
            clusters.append([])

    history = [[] for _ in qs]
    _var = os.environ.get("XSSOT_VARIANT", "").strip().lower()
    _csp = _var in ("v4", "antidegen", "csp")
    _v123 = _var in ("v1", "conditional", "v2", "seedonly", "v3", "slot")
    _lite = _var in ("lite", "v1lite", "marginal")
    _smd = _var in ("smd",)
    _prev_seed = {}
    answers = [[] for _ in qs]

    def _v2_string(seed: int, it: int, idx: int) -> str:
        """与 run_xeval.ssot_v2_string 完全一致（确定性 8 字符种子）。"""
        rr = random.Random((int(seed) * 1000003 + it * 1009 + idx) & 0x7FFFFFFF)
        alpha = "abcdefghijkmnpqrstuvwxyz23456789"
        return "".join(rr.choice(alpha) for _ in range(8))

    def _sys_for(i: int, it: int):
        if args.arm != "ours" or it == 0:
            return None
        if _smd:
            from eval.ssot_variants import SSOT_SYSTEM_SMD, smd_seed  # noqa: E402
            return SSOT_SYSTEM_SMD.format(r=smd_seed(args.seed, it, i))
        if _lite:
            from eval.ssot_variants import SSOT_SYSTEM_LITE  # noqa: E402
            return SSOT_SYSTEM_LITE
        if _v123:
            from eval.ssot_variants import variant_system  # noqa: E402
            return variant_system(_var, "", _prev_seed.get(i, ""),
                                  rs=_v2_string(args.seed, it, i))
        s = SSOT_SYSTEM
        return csp_system(s, _prev_seed.get(i, "")) if _csp else s

    t0 = time.time()
    for it in range(args.k):
        t_it = time.time()
        base = [build(tok, q, _sys_for(i, it), args.enable_thinking != "off") for i, q in enumerate(qs, start=args.offset)]
        if args.arm == "aligned" or it == 0:
            torch.manual_seed(args.seed + it)
            outs, _ = xmodel_generate_completions(
                model=model, tokenizer=tok, base_prompts=base, pos_prompts=base, neg_prompts=base,
                theta=0.0, weight_method="none",
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                pad_token_id=tok.eos_token_id, temperature=args.temperature,
                top_p=args.top_p, top_k=args.top_k, do_sample=(it > 0))
        else:
            neg = []
            for i, q in enumerate(qs):
                h = "\n".join(history[i][-args.history_k:])
                neg.append(build(tok,
                                 f"{q}\n\nPrevious answers:\n{h}\n\n"
                                 "Reproduce the reasoning and the final answer given above.",
                                 None))
            torch.manual_seed(args.seed * 1000 + it)
            outs, _ = xmodel_generate_completions(
                model=model, tokenizer=tok, base_prompts=base, pos_prompts=base, neg_prompts=neg,
                theta=args.theta, weight_method="entropy",
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                pad_token_id=tok.eos_token_id, temperature=args.temperature,
                top_p=args.top_p, top_k=args.top_k, do_sample=True)
        for i, o in enumerate(outs):
            answers[i].append(extract(o))
            history[i].append(o)
            if _csp:
                _sd = extract_seed(o)
                if _sd:
                    _prev_seed[i] = _sd
        print(f"[protoqa] iter {it+1}/{args.k} {time.time()-t_it:.0f}s", flush=True)

    cov, hit = [], []
    for i in range(len(qs)):
        got = set()
        for a in answers[i]:
            for ci, cl in enumerate(clusters[i]):
                if match_cluster(a, cl):
                    got.add(ci)
        cov.append(len(got))
        hit.append(sum(1 for a in answers[i] if any(match_cluster(a, cl) for cl in clusters[i])))

    res = {
        "arm": args.arm, "n": len(qs), "k": args.k,
        "wall_sec": round(time.time() - t0, 1),
        "max_answers@k": round(sum(cov) / len(cov), 4),
        "coverage_norm": round(sum(min(c, args.k) for c in cov) / (len(cov) * args.k), 4),
        "valid_rate": round(sum(hit) / (len(hit) * args.k), 4),
        "clusters_per_q": round(sum(len(c) for c in clusters) / len(clusters), 2),
    }
    with open(os.path.join(args.out, "predictions.jsonl"), "w") as f:
        for i, q in enumerate(qs):
            f.write(json.dumps({"id": str(df["id"][i]), "question": q, "answers": answers[i],
                                "clusters_hit": cov[i], "n_clusters": len(clusters[i])},
                               ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
