"""官方质量分：Skywork-Reward-Gemma-2-27B-v0.2 + 官方 1–10 阈值映射。

与仓库自带 `score.py` 完全一致的评分口径：
  raw = rm(chat_template([user=prompt, assistant=generation])).logits[:, 0]
  score = bisect_left(reward_thresholds, raw) + 1        # 1..10

与 `score_xeval.py`(1.7B RM) 的区别:
  * 这是**论文口径**，可以和 NoveltyBench/G2 论文的数字对照
  * 27B bf16 ≈ 54 GB，需要 3–4 张 4090 (device_map="auto")
  * 用 sdpa 代替 flash-attn 2，避免在本机编译

用法:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python eval/novelty-bench/src/score_official.py \
        --eval-dir results/novelty/m3/full100/g2 --device-map auto
"""

from __future__ import annotations

import argparse
import bisect
import json
import os

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 官方 score.py 里的阈值 (Gemma-2-27B-v0.2 专用)
REWARD_THRESHOLDS = [
    -7.71875, -6.28125, -6.0, -5.71875, -5.5, -5.0, -4.375, -3.4375, -2.046875,
]


def transform_raw_reward(reward: float) -> int:
    """1..10, 与官方实现一致。"""
    return bisect.bisect_left(REWARD_THRESHOLDS, reward) + 1


def load_rm(path: str, device_map: str, dtype: torch.dtype, max_memory: dict | None = None):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        torch_dtype=dtype,
        device_map=device_map,
        max_memory=max_memory,
        attn_implementation="sdpa",
        num_labels=1,
    ).eval()
    return model, tok


@torch.inference_mode()
def score_batch(rm, tokenizer, prompts, generations, max_length=2048):
    convs = [
        [{"content": p, "role": "user"}, {"content": g, "role": "assistant"}]
        for p, g in zip(prompts, generations)
    ]
    batch = tokenizer.apply_chat_template(
        convs, tokenize=True, padding=True, truncation=True,
        max_length=max_length, return_tensors="pt", return_dict=True,
    ).to(rm.device)
    return rm(**batch).logits[:, 0].float().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--rm", default="models/skywork-rm-gemma-2-27b-v0.2")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-memory-gib", type=float, default=0.0,
                    help=">0 时给每张可见卡设上限(GB), 并把其余层溢到 CPU; 用于卡被他人占用时")
    ap.add_argument("--cpu-gib", type=float, default=24.0, help="CPU 溢出预算 (GB)")
    ap.add_argument("--limit", type=int, default=0, help="只打分前 N 题（快速迭代）")
    args = ap.parse_args()

    part_file = os.path.join(args.eval_dir, "partitions.jsonl")
    with open(part_file, encoding="utf-8") as f:
        instances = [json.loads(line) for line in f]

    dtype = getattr(torch, args.dtype)
    print(f"[official] {len(instances)} instances, rm={args.rm}, device_map={args.device_map}")
    max_memory = None
    if args.max_memory_gib > 0:
        n_gpu = torch.cuda.device_count()
        max_memory = {i: f"{args.max_memory_gib}GiB" for i in range(n_gpu)}
        max_memory["cpu"] = f"{args.cpu_gib}GiB"
        print(f"[official] max_memory={max_memory}")
    rm, tok = load_rm(args.rm, args.device_map, dtype, max_memory)
    devs = {p.device for p in rm.parameters()}
    print(f"[official] loaded, dtype={next(rm.parameters()).dtype}, devices={sorted(map(str, devs))}")

    if args.limit:
        instances = instances[: args.limit]
        print(f"[official] limit -> {len(instances)} prompts")
    out_file = os.path.join(args.eval_dir, "scores_official.jsonl")
    raws, scores10, distincts = [], [], []
    with open(out_file, "w", encoding="utf-8") as fout:
        for k, inst in enumerate(instances, 1):
            gens = inst["generations"]
            r_chunk = []
            for i in range(0, len(gens), args.batch_size):
                chunk = gens[i:i + args.batch_size]
                r_chunk += score_batch(rm, tok, [inst["prompt"]] * len(chunk), chunk, args.max_length)
            s10 = [transform_raw_reward(r) for r in r_chunk]
            row = {**inst, "raw_scores": r_chunk, "scores": s10,
                   "mean_raw": float(np.mean(r_chunk)), "mean_scores": float(np.mean(s10))}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            raws.append(row["mean_raw"])
            scores10.append(row["mean_scores"])
            distincts.append(inst["distinct"])
            if k % 10 == 0:
                print(f"[official] {k}/{len(instances)}  raw={np.mean(raws):.3f} score={np.mean(scores10):.3f}")

    summary = {
        "n_prompts": len(instances),
        "mean_distinct": float(np.mean(distincts)),
        "mean_raw_reward": float(np.mean(raws)),
        "mean_score_1_10": float(np.mean(scores10)),
        "rm_model": args.rm,
        "scale": "official (Gemma-2-27B thresholds)",
    }
    with open(os.path.join(args.eval_dir, "summary_official.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[official] distinct={summary['mean_distinct']:.4f} "
          f"raw={summary['mean_raw_reward']:.4f} score1-10={summary['mean_score_1_10']:.4f}")
    return summary


if __name__ == "__main__":
    main()
