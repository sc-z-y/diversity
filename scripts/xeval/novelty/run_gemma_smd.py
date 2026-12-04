#!/usr/bin/env python
"""Gemma-4 上的 SMD：用原生 generate + LogitsProcessor 实现对比栅。

背景：我们的多流引擎（modeling/xmodel_entropy.py）在 Gemma-4 的自定义解码循环上
会从第 2-3 个 token 起产生乱码（θ=0 也复现），是 cache 兼容问题，不是方法问题。
这里用等价实现：anchor 走原生 generate，处理器每步对 neg 流做一次前向（teacher-forcing
在 anchor 已生成的 token 上），按 margin 门控改写 logits。

    z_final = z_anchor − α·(z_neg − z_anchor),  α = θ·σ(margin/τ),  margin = max(z_neg) − max(z_anchor)

用法：
  python scripts/xeval/novelty/run_gemma_smd.py --model models/gemma-4-E4B-it \
      --out results/novelty/gemma-4-e4b/smd-t050 --k 10 --max_examples 100 --theta 0.5
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import LogitsProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "rx", os.path.join(ROOT, "eval/novelty-bench/src/run_xeval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class SMDContrast(LogitsProcessor):
    """每步对 neg 流做一次前向，按 margin 门控把 anchor logits 往反方向推。"""

    def __init__(self, model, neg_ids, neg_attn, theta, tau=1.0, prompt_len=0,
                 alpha_fixed=None):
        self.model = model
        self.neg_ids = neg_ids
        self.neg_attn = neg_attn
        self.theta = theta
        self.tau = tau
        self.prompt_len = prompt_len
        self.alpha_fixed = alpha_fixed
        self.cache = None
        self.consumed = 0          # 已被 neg 流消费的生成 token 数
        self.alphas = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen = input_ids[:, self.prompt_len:]
        if self.cache is None:
            out = self.model(input_ids=self.neg_ids, attention_mask=self.neg_attn,
                             use_cache=True, return_dict=True)
            self.cache = out.past_key_values
            self._last = out.logits[:, -1, :]
        while self.consumed < gen.shape[1]:
            tok = gen[:, self.consumed:self.consumed + 1]
            self.neg_ids = torch.cat([self.neg_ids, tok], dim=1)
            self.neg_attn = torch.cat([self.neg_attn, self.neg_attn.new_ones((1, 1))], dim=1)
            self.consumed += 1
            if self.consumed < gen.shape[1]:
                prep = self.model.prepare_inputs_for_generation(
                    self.neg_ids, past_key_values=self.cache, attention_mask=self.neg_attn)
                out = self.model(**prep, use_cache=True, return_dict=True)
                self.cache = out.past_key_values
                self._last = out.logits[:, -1, :]
        z_neg = self._last
        margin = (z_neg.max(dim=-1).values - scores.max(dim=-1).values)
        if self.alpha_fixed is not None:
            alpha = torch.full_like(margin, float(self.alpha_fixed))
        else:
            alpha = self.theta * torch.sigmoid(margin / self.tau)
        self.alphas.append(float(alpha.mean()))
        return scores - alpha.unsqueeze(-1) * (z_neg - scores)


class SelfRepeatLock(LogitsProcessor):
    """SRL：生成段内出现过的 (n-1)-gram 不许再接同一后继。"""

    def __init__(self, prompt_len, n=3):
        self.prompt_len = int(prompt_len)
        self.n = int(n)
        self.bans = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        n = self.n
        if n < 2:
            return scores
        gen = input_ids[0, self.prompt_len:].tolist()
        if len(gen) < n:
            return scores
        key = gen[-(n - 1):]
        ban = set()
        for j in range(len(gen) - n + 1):
            if gen[j:j + n - 1] == key:
                ban.add(gen[j + n - 1])
        if ban:
            idx = torch.tensor(sorted(ban), device=scores.device, dtype=torch.long)
            scores[:, idx] = float("-inf")
            self.bans += len(ban)
        return scores


def build(tok, user, system, enable_thinking=False):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}]
    kw = {}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max_examples", type=int, default=100)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["smd", "aligned"], default="smd")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--sys-variant", choices=["v2", "v1", "none", "key"], default="v2",
                    help="v2=显式种子（SMD 主配方）；v1=不带种子的私有选择；none=去掉 SCS；key=选择键版")
    ap.add_argument("--self-repeat-n", type=int, default=0,
                    help="SRL 的 n（>=2 开启；0=关闭）")
    ap.add_argument("--alpha-fixed", type=float, default=None,
                    help="固定 alpha（去掉 CMG）；不设则用 theta*sigmoid(margin/tau)")
    a = ap.parse_args()

    rx = _load_runner()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True,
        attn_implementation=os.environ.get("XMODEL_ATTN", "eager")).eval()

    from datasets import load_dataset
    ds = load_dataset("yimingzhang/novelty-bench", split="curated")
    ds = ds.select(range(min(a.max_examples, len(ds))))
    items = [(i, str(x["prompt"])) for i, x in enumerate(ds)]
    items = items[a.shard::a.num_shards]
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    with open(os.path.join(a.out, "generations.jsonl"), "w") as f, \
         open(os.path.join(a.out, "gen_stats.jsonl"), "w") as fs:
        stats = []
        for i, q in items:
            outs = []
            for it in range(a.k):
                torch.manual_seed(a.seed + it)
                if a.mode == "aligned" or it == 0:
                    prompt = build(tok, q, None)
                    proc, extra = [], {}
                else:
                    if a.sys_variant == "none":
                        sys_p = None
                    elif a.sys_variant == "v1":
                        from eval.ssot_variants import SSOT_SYSTEM_LITE
                        sys_p = SSOT_SYSTEM_LITE
                    elif a.sys_variant == "key":
                        from eval.ssot_variants import SSOT_SYSTEM_SMD_KEY
                        sys_p = SSOT_SYSTEM_SMD_KEY.format(r=rx.ssot_v2_string(a.seed, it, i))
                    else:
                        r = rx.ssot_v2_string(a.seed, it, i)
                        sys_p = rx.ssot_v2_system(r, "")
                    prompt = build(tok, q, sys_p)
                    neg_prompt = build(tok, rx.get_negative_generic_prompt(q), None)
                    neg_enc = tok(neg_prompt, return_tensors="pt").to("cuda:0")
                    enc_p = tok(prompt, return_tensors="pt").to("cuda:0")
                    _plen = enc_p["input_ids"].shape[1]
                    proc = [SMDContrast(model, neg_enc["input_ids"], neg_enc["attention_mask"],
                                        a.theta, a.tau, prompt_len=_plen,
                                        alpha_fixed=a.alpha_fixed)]
                    if a.self_repeat_n >= 2:
                        proc.append(SelfRepeatLock(_plen, a.self_repeat_n))
                    extra = {"logits_processor": proc}
                enc = tok(prompt, return_tensors="pt").to("cuda:0")
                # 与主流水线一致：第 1 条 greedy，其余采样
                kw = dict(max_new_tokens=a.max_new_tokens, do_sample=(it > 0),
                          pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **extra)
                if it > 0:
                    kw.update(temperature=1.0, top_k=50, top_p=1.0)
                with torch.inference_mode():
                    g = model.generate(**enc, **kw)
                txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                outs.append(txt)
                st = {"prompt_idx": i, "iter": it,
                      "alpha_mean": (sum(proc[0].alphas) / len(proc[0].alphas)) if proc and proc[0].alphas else 0.0}
                stats.append(st)
                fs.write(json.dumps(st) + "\n")
                fs.flush()
            f.write(json.dumps({"idx": i, "prompt": q, "generations": outs, "model": a.model,
                                "config": ("smd" if a.mode == "smd" else "aligned")},
                               ensure_ascii=False) + "\n")
            f.flush()
            if len(stats) % (10 * a.k) == 0:
                print(f"[{a.mode}] shard{a.shard} done {len(stats)//a.k} prompts ({time.time() - t0:.0f}s)", flush=True)
    print(f"[{a.mode}] DONE {len(items)} prompts x {a.k} -> {a.out} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
