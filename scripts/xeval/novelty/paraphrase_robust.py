"""释义鲁棒的分区数（P-distinct）：合并语义质心过近的 luna 等价类。

动机：luna v1.1 会把"同一意思的不同措辞"拆成多个类（例：8 条不同措辞的新年祝福
被判为 8 类，而 DeBERTa 判为 1 类）。这会让"措辞型"方法（VP）在 distinct_k 上虚高。

做法：
  1) 读 luna 的 partition（每题 10 个类标签）
  2) 用 bge-large 编码 10 条答案，按类求质心
  3) 贪心合并质心余弦 >= tau 的类
  4) P-distinct = 合并后的类数

用法:
  python paraphrase_robust.py --dirs <arm1> <arm2> ... --tau 0.90 0.95
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def merge_count(embs, parts, tau):
    """embs: [n,d] normalized; parts: [n] ints -> merged class count."""
    cls = {}
    for e, p in zip(embs, parts):
        cls.setdefault(p, []).append(e)
    cents = np.array([np.mean(v, axis=0) for v in cls.values()])
    cents = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
    n = len(cents)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if float(cents[i] @ cents[j]) >= tau:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.90, 0.95])
    ap.add_argument("--model", default="models/bge-large-en-v1.5")
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(a.model, device="cpu")

    for d in a.dirs:
        p = os.path.join(d, "v1.1_luna_new", "partitions.jsonl")
        if not os.path.exists(p):
            print(f"{d}: 缺 luna 分区")
            continue
        rows = [json.loads(l) for l in open(p)]
        base = [len(set(r["partition"])) for r in rows]
        out = {t: [] for t in a.taus}
        for r in rows:
            embs = enc.encode(r["generations"], normalize_embeddings=True,
                              batch_size=32, show_progress_bar=False)
            for t in a.taus:
                out[t].append(merge_count(embs, r["partition"], t))
        line = f"{os.path.basename(d):42s} luna={st.mean(base):5.2f}"
        for t in a.taus:
            line += f"  P@{t:.2f}={st.mean(out[t]):5.2f}"
        print(line)


if __name__ == "__main__":
    main()
