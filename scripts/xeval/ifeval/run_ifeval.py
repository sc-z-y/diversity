"""IFEval（Google, 541 prompts）上的一致性守卫：aligned vs SSoT prompt。

目的：证明 SSoT 的格式指令没有破坏"精确指令跟随"。
k=1、贪心，所以 ACD 不参与（无历史），只隔离 prompt 层。

判分：官方 instruction_following_eval 代码，raw（整段输出）与 clean（只取
<answer> 内容）两套口径都报——格式包装的代价与内容本身的合规性要分开看。

生成结果先落盘为 responses_raw.jsonl；若已存在则跳过生成直接判分（--force 强制重跑）。

用法:
  python run_ifeval.py --arm aligned --out results/ifeval/aligned-greedy
  python run_ifeval.py --arm ssot    --out results/ifeval/ssot-greedy
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)  # 让 instruction_following_eval 可导入

from instruction_following_eval import evaluation_lib as EL  # noqa: E402

from eval.ssot_variants import (  # noqa: E402
    SSOT_SYSTEM,
    SSOT_SYSTEM_SEEDLEN,
    SSOT_SYSTEM_MULTISEED,
    SSOT_SYSTEM_SEEDFIX,
    SSOT_SYSTEM_SMD,
    SSOT_SYSTEM_SMD_SAFE,
    SSOT_SYSTEM_SMD_KEY,
    SSOT_SYSTEM_LITE,
    smd_seed,
    variant_system as _variant_system,
)
SSOT_SYSTEM_NOFMT = (' You must produce exactly one unique and diverse answer. To do this, first generate a complex random string between <random_string> and </random_string>, and manipulate this string to guide any stochastic decisions within <thinking> and </thinking> tags. Then provide your final answer.')
SSOT_SYSTEM_GUARD = SSOT_SYSTEM + (
    " If the request specifies output formatting constraints (length, capitalization, "
    "structure, bullet points, ending phrases, JSON), those constraints take priority "
    "over this instruction."
)


def strip_ssot(t: str) -> str:
    # v2: 去掉开头一行 `SEED: <随机串>`
    m0 = re.match(r"\s*(?:SEED|Seed|seed)\s*[:：]\s*\S+[^\n]*\n*", t)
    if m0:
        t = t[m0.end():]
    t = re.sub(r"</?seed>", "", t, flags=re.I)
    m = re.findall(r"<answer>(.*?)</answer>", t, re.S | re.I)
    if m:
        return m[-1].strip()
    m = re.findall(r"</thinking>\s*(.+)", t, re.S | re.I)
    return m[-1].strip() if m else t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/ifeval_input_data.jsonl"))
    ap.add_argument("--enable_thinking", choices=["auto", "off"], default="auto",
                    help="off: Qwen3 模板注入空 think 块（IFEval 协议应与 NB 一致）")
    ap.add_argument("--arm", choices=["aligned", "ssot", "ssot_guard", "ssot_nofmt",
                                       "ssot_v1", "ssot_v1cond", "ssot_seedlen", "ssot_antidegen",
                                       "ssot_multiseed", "v2fix", "ssot_antidegen_rep3", "smd",
                                       "smd_safe", "smd_safe_nosrl", "smd_nosrl",
                                       "smd_key", "smd_key_nosrl",
                                       "smd_v1", "smd_v1_nosrl"],
                    required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=1280)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--aligned_model_name_or_path", default="models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    raw_path = os.path.join(args.out, "responses_raw.jsonl")

    wall = 0.0
    if os.path.exists(raw_path) and not args.force:
        got = {}
        for line in open(raw_path):
            o = json.loads(line)
            got[o["key"]] = o["response"]
        missing = [r["key"] for r in rows if r["key"] not in got]
        if missing:
            raise SystemExit(f"resume 失败：缺 {len(missing)} 条（首条 key={missing[0]}），请加 --force")
        outs = [got[r["key"]] for r in rows]
        print(f"[ifeval] 复用已生成结果 {len(outs)} 条", flush=True)
    else:
        import torch
        from eval.xmodel_utils import load_xmodel_and_tokenizer, xmodel_generate_completions

        model, tok = load_xmodel_and_tokenizer(
            aligned_model_name_or_path=args.aligned_model_name_or_path,
            base_model_name_or_path=args.aligned_model_name_or_path,
            device_aligned="cuda:0", device_base="cuda:1",
            stream_models=("aligned", "aligned", "aligned"), skip_base=True,
            threshold=0.1, alpha=1.0, bottom=0.1,
            gate_signal="entropy", reuse_anchor_as_pos=False,
            self_repeat_n=(3 if args.arm in ("v2fix", "ssot_antidegen_rep3", "smd", "smd_safe", "smd_key", "smd_v1") else 0),
            dtype="bfloat16", keep_stats=False,
        )
        torch.cuda.set_device(model.aligned.device)

        _static = {"ssot_guard": SSOT_SYSTEM_GUARD, "ssot_nofmt": SSOT_SYSTEM_NOFMT,
                   "ssot": SSOT_SYSTEM, "ssot_multiseed": SSOT_SYSTEM_MULTISEED,
                   "ssot_antidegen": SSOT_SYSTEM_SEEDFIX}
        prompts = []
        for _i, r in enumerate(rows):
            if args.arm in ("ssot_v1", "ssot_v1cond"):
                # 条件注入: 逐题检测格式契约 (k=1 无历史, 与 NoveltyBench 侧同一检测器)
                sys_p = _variant_system("v1", r["prompt"])
            elif args.arm == "ssot_seedlen":
                sys_p = SSOT_SYSTEM_SEEDLEN
            else:
                sys_p = _static.get(args.arm)
            if args.arm == "v2fix":
                # v2 修复配置: 无标签种子 prompt + 逐题确定性 8 字符串 (与 run_xeval 同源)
                import random as _random
                _rr = _random.Random((int(args.seed) * 1000003 + _i * 1009 + _i) & 0x7FFFFFFF)
                _r = "".join(_rr.choice("abcdefghijkmnpqrstuvwxyz23456789") for _ in range(8))
                sys_p = ("Answer with exactly one response. Use the random string {r} as your "
                         "source of randomness.\n"
                         "1. If the question admits multiple valid answers, let {r} "
                         "deterministically pick which one you give; prefer an answer that a "
                         "typical assistant would NOT give first.\n"
                         "2. If the question has a single correct answer, answer it correctly "
                         "and do not invent alternatives.\n"
                         "3. Do not write a thinking block. Never repeat {r} in your answer.\n"
                         "4. Return only the final answer, with no preamble.\n").format(r=_r)
            elif args.arm in ("smd", "smd_nosrl", "smd_safe", "smd_safe_nosrl",
                              "smd_key", "smd_key_nosrl"):
                # 主方法 prompt: 与 NB/ProtoQA 同源的 SMD 系列（无 SEED 行）
                _r = smd_seed(int(args.seed), 0, _i)
                if args.arm.startswith("smd_safe"):
                    _tpl = SSOT_SYSTEM_SMD_SAFE
                elif args.arm.startswith("smd_key"):
                    _tpl = SSOT_SYSTEM_SMD_KEY
                else:
                    _tpl = SSOT_SYSTEM_SMD
                sys_p = _tpl.format(r=_r)
            elif args.arm in ("smd_v1", "smd_v1_nosrl"):
                # v1（marginal）：无种子，SSOT_SYSTEM_LITE
                sys_p = SSOT_SYSTEM_LITE
            msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) + \
                   [{"role": "user", "content": r["prompt"]}]
            _tkw = {"enable_thinking": False} if args.enable_thinking == "off" else {}
            prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True, **_tkw))

        # 分块生成 + 逐块落盘：OOM 时可从断点续跑，不必从头再来
        done = {}
        if os.path.exists(raw_path):
            for line in open(raw_path):
                o = json.loads(line)
                done[o["key"]] = o["response"]
        todo = [i for i, r in enumerate(rows) if r["key"] not in done]
        print(f"[ifeval] 已有 {len(done)} 条，待生成 {len(todo)} 条", flush=True)
        t0 = time.time()
        CH = args.chunk
        for c0 in range(0, len(todo), CH):
            idx = todo[c0:c0 + CH]
            torch.manual_seed(args.seed + c0)
            if os.environ.get("XMODEL_BATCH") == "0":
                # IFEval 是 theta=0 的纯贪心生成，不需要 xmodel 的自定义 cache 循环；
                # Qwen3.5 的 hybrid cache 在自定义循环里会逐 token 复制，必须用 HF generate。
                from eval.utils import generate_completions
                part = generate_completions(
                    model=model.aligned, tokenizer=tok,
                    prompts=[prompts[i] for i in idx],
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tok.eos_token_id,
                    temperature=1.0, top_p=1.0, top_k=50,
                    do_sample=False,
                )
            else:
                part, _ = xmodel_generate_completions(
                    model=model, tokenizer=tok,
                    base_prompts=[prompts[i] for i in idx],
                    pos_prompts=[prompts[i] for i in idx],
                    neg_prompts=[prompts[i] for i in idx],
                    theta=0.0, weight_method="none",
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                    pad_token_id=tok.eos_token_id, temperature=1.0, top_p=1.0, top_k=50,
                    do_sample=False,
                )
            with open(raw_path, "a") as f:
                for i, o in zip(idx, part):
                    f.write(json.dumps({"key": rows[i]["key"], "response": o}, ensure_ascii=False) + "\n")
                    done[rows[i]["key"]] = o
            print(f"[ifeval] 进度 {len(done)}/{len(rows)}", flush=True)
        wall = time.time() - t0
        outs = [done[r["key"]] for r in rows]

    p2r = {r["prompt"]: o for r, o in zip(rows, outs)}
    p2r_clean = {r["prompt"]: strip_ssot(o) for r, o in zip(rows, outs)}
    inputs = [EL.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"],
                              prompt=r["prompt"], kwargs=r["kwargs"]) for r in rows]
    strict = [EL.test_instruction_following_strict(i, p2r) for i in inputs]
    loose = [EL.test_instruction_following_loose(i, p2r) for i in inputs]
    strict_c = [EL.test_instruction_following_strict(i, p2r_clean) for i in inputs]
    loose_c = [EL.test_instruction_following_loose(i, p2r_clean) for i in inputs]

    def prompt_acc(res):
        return sum(1 for x in res if x.follow_all_instructions) / len(res)

    def inst_acc(res):
        n = sum(len(x.follow_instruction_list) for x in res)
        return sum(sum(x.follow_instruction_list) for x in res) / n

    res = {
        "arm": args.arm, "n": len(rows), "gen_sec": round(wall, 1),
        "prompt_acc_strict": round(prompt_acc(strict), 4),
        "prompt_acc_loose": round(prompt_acc(loose), 4),
        "inst_acc_strict": round(inst_acc(strict), 4),
        "inst_acc_loose": round(inst_acc(loose), 4),
        "avg_resp_chars": round(sum(len(o) for o in outs) / len(outs), 1),
        "clean_prompt_acc_strict": round(prompt_acc(strict_c), 4),
        "clean_prompt_acc_loose": round(prompt_acc(loose_c), 4),
        "clean_inst_acc_strict": round(inst_acc(strict_c), 4),
        "clean_inst_acc_loose": round(inst_acc(loose_c), 4),
    }
    with open(os.path.join(args.out, "responses.jsonl"), "w") as f:
        for r, o, s, l, sc, lc in zip(rows, outs, strict, loose, strict_c, loose_c):
            f.write(json.dumps({"key": r["key"], "response": o, "strict": s.follow_instruction_list,
                                "loose": l.follow_instruction_list,
                                "clean_strict": sc.follow_instruction_list,
                                "clean_loose": lc.follow_instruction_list,
                                "ids": r["instruction_id_list"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
