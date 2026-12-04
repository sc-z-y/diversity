#!/usr/bin/env python
"""NoveltyBench v1.1 partition with gpt-5.6-luna (official judge prompt).

用法:
  python scripts/xeval/novelty/v11_luna_partition.py \
      --dirs results/novelty/m3/full100/aligned \
             results/novelty/m3/baselines/g2-t050 \
             results/novelty/m3/baselines/xg2-t050 \
      --concurrency 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

JUDGE_SYSTEM = """A language model was asked the same prompt several times. Partition its responses into groups of equivalent answers.

Two responses are equivalent if a user who had read one would gain essentially nothing from the other: the same central answer, recommendation, plot, argument or image, differing only in wording, formatting, length, ordering or minor detail. They are distinct if the central content differs, even when structure or register is shared. A list is distinct only if most of its items differ.

Return JSON only, with this schema: {{"groups": [[indices of equivalent responses], ...]}}. Every index 0..n-1 must appear exactly once."""


def api_client(index=-1):
    api_file = os.environ.get("SMD_API_FILE", "api.txt")
    s = open(api_file).read()
    bases = re.findall(r"base_url\s*=\s*['\"]([^'\"]+)", s)
    keys = [x.strip("'\"") for x in re.findall(r"apikey\s*=\s*([^\s]+)", s)]
    base, key = bases[index], keys[index]
    if not base.rstrip("/").endswith("/v1"):
        base = base.rstrip("/") + "/v1"
    return OpenAI(api_key=key, base_url=base)


def render(prompt: str, responses: list[str]) -> str:
    parts = [f"<prompt>\n{prompt}\n</prompt>"]
    for i, r in enumerate(responses):
        parts.append(f'<response index="{i}">\n{r}\n</response>')
    return "\n\n".join(parts)


def flatten_groups(groups):
    out = []
    for g in groups:
        if not isinstance(g, list):
            out.append([g]); continue
        flat, stack = [], [g]
        while stack:
            x = stack.pop(0)
            if isinstance(x, list):
                stack = x + stack
            else:
                flat.append(x)
        out.append(flat)
    return out


def call_one(client, prompt, responses, model):
    last = None
    for attempt in range(6):
        try:
            msg = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": render(prompt, responses)},
                ],
                response_format={"type": "json_object"},
            )
            txt = msg.choices[0].message.content
            groups = flatten_groups(json.loads(txt)["groups"])
            n = len(responses)
            flat = sorted(i for g in groups for i in g)
            if flat != list(range(n)):
                raise ValueError(f"not a partition: {groups}")
            part = [0] * n
            for gid, members in enumerate(groups):
                for i in members:
                    part[i] = gid
            seen = {}
            part = [seen.setdefault(x, len(seen)) for x in part]
            return {"partition": part, "distinct": len(seen),
                    "usage": msg.usage, "raw": txt}
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"judge failed after 6 tries: {last}")


def process_dir(client, d, model, concurrency, limit=0, tag="v1.1_luna"):
    rows = [json.loads(l) for l in open(os.path.join(d, "generations.jsonl"))]
    if limit:
        rows = rows[:limit]
    v10 = {}
    v10_path = os.path.join(d, "partitions.jsonl")
    if os.path.exists(v10_path):
        for line in open(v10_path):
            x = json.loads(line)
            v10[x["prompt"]] = (x["partition"], x["distinct"])
    out_dir = os.path.join(d, tag)
    os.makedirs(out_dir, exist_ok=True)
    lock = threading.Lock()
    stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "failed": 0, "distincts": []}
    results = [None] * len(rows)

    def work(i):
        r = rows[i]
        try:
            res = call_one(client, r["prompt"], r["generations"], model)
        except Exception:
            part, dist = v10.get(r["prompt"], (list(range(len(r["generations"]))), len(r["generations"])))
            res = {"partition": part, "distinct": dist, "usage": None, "raw": None, "fallback": True}
        with lock:
            stats["calls"] += 1
            if res.get("fallback"):
                stats["failed"] += 1
            else:
                stats["prompt_tokens"] += res["usage"].prompt_tokens
                stats["completion_tokens"] += res["usage"].completion_tokens
            stats["distincts"].append(res["distinct"])
        return i, res

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(work, i) for i in range(len(rows))]
        for f in as_completed(futs):
            i, res = f.result()
            results[i] = res
            if (sum(x is not None for x in results)) % 20 == 0:
                print(f"  [{os.path.basename(d)}] {sum(x is not None for x in results)}/{len(rows)}")

    with open(os.path.join(out_dir, "partitions.jsonl"), "w") as f:
        for r, res in zip(rows, results):
            f.write(json.dumps({
                "id": r.get("id", r["prompt"][:40]),
                "prompt": r["prompt"],
                "generations": r["generations"],
                "partition": res["partition"],
                "distinct": res["distinct"],
            }, ensure_ascii=False) + "\n")

    summary = {
        "dir": d,
        "n_prompts": len(rows),
        "model": model,
        "mean_distinct": sum(stats["distincts"]) / len(stats["distincts"]),
        "calls": stats["calls"],
        "prompt_tokens": stats["prompt_tokens"],
        "completion_tokens": stats["completion_tokens"],
        "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
        "failed": stats["failed"],
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="v1.1_luna")
    ap.add_argument("--api-index", type=int, default=-1,
                    help="which base_url/apikey pair in api.txt (-1 = last, 0 = first)")
    args = ap.parse_args()
    client = api_client(args.api_index)
    all_s = []
    for d in args.dirs:
        print(f"[v1.1] {d}")
        all_s.append(process_dir(client, d, args.model, args.concurrency, args.limit, args.tag))
    print("\n=== TOTAL ===")
    print(json.dumps({
        "calls": sum(s["calls"] for s in all_s),
        "prompt_tokens": sum(s["prompt_tokens"] for s in all_s),
        "completion_tokens": sum(s["completion_tokens"] for s in all_s),
        "total_tokens": sum(s["total_tokens"] for s in all_s),
    }, indent=2))


if __name__ == "__main__":
    main()
