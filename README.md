# Seeded Margin Decoding (SMD)

Official code release for the paper **“Seeded Margin Decoding: Randomize the Choice, Not the Text”**
(placeholder title; update with the camera-ready title).

SMD is a decoding-time method for open-ended diverse generation. Its central idea is to separate

- **what to say** — a semantic choice among valid answers, controlled by a *latent selection key* at the prompt level (**SCS**), and
- **how to say it** — a faithful surface decoder that only prevents falling back to previous answers (**EC + CMG + SRL**).

The method has a single hyper-parameter `θ` and supports two prompt estimators:

| variant | key | when to use |
|---|---|---|
| **v2** (keyed) | driver-side 8-char key, never written to the output | models with key-echo rate `ε ≤ 1%` |
| **v1** (marginal) | no key; “privately pick a non-obvious angle” | models with `ε > 1%` (e.g., Qwen3.5) |

`ε = P(key ⊂ answer)` is measured on a 100-prompt calibration set; the rule is applied uniformly to a model across tasks.

---

## Repository layout

```text
.
├── eval/
│   ├── ssot_variants.py              # prompts: SMD (v2), LITE (v1), SMD_SAFE, SMD_KEY
│   ├── utils.py                      # plain HF generate_completions
│   ├── xmodel_utils.py               # model loading + multi-stream generation
│   └── novelty-bench/src/
│       ├── run_xeval.py              # NoveltyBench runner (adapted from NoveltyBench)
│       ├── partition.py              # semantic partition (classifier)
│       └── score_official.py         # quality scoring with a reward model
├── modeling/
│   └── xmodel_entropy.py             # EC / CMG / SRL implementation
├── scripts/
│   └── xeval/
│       ├── novelty/run_gemma_smd.py  # native-generate port (Qwen3.5 / Gemma-4)
│       ├── novelty/v11_luna_partition.py
│       ├── novelty/paraphrase_robust.py
│       ├── protoqa/run_protoqa.py
│       ├── ifeval/run_ifeval.py
│       ├── ifeval/instruction_following_eval/   # Google IFEval (Apache-2.0)
│       └── gpqa/run_gpqa_v2.py
├── scripts/run_*.sh                  # example commands
├── requirements.txt
├── THIRD_PARTY.md
└── LICENSE
```

---

## Installation

Python 3.10 or 3.11.

```bash
git clone https://github.com/sc-z-y/diversity.git
cd diversity
pip install -r requirements.txt
```

Notes:

- Most models run with `transformers >= 4.51`.
- **Qwen3.5** uses the `qwen3_5` architecture and needs `transformers >= 5.21`; use a separate environment if your main stack is 4.x.
- `sentence-transformers` is only needed for the paraphrase-robust metric `P@τ`.
- The reward-model scorer and the luna partitioner need a local model / API key, respectively.

---

## Data and models

We do not redistribute datasets or model weights. Expected local paths (override with CLI flags):

```text
data/novelty/           # yimingzhang/novelty-bench, split=curated (HF datasets cache is fine)
data/protoqa/val.parquet
data/ifeval_input_data.jsonl
data/gpqa/lmarena.parquet
models/<your-model>/
```

Model paths are passed through `--aligned_model_name_or_path` (and `--base_model_name_or_path`).
The defaults in the code are examples only.

For the luna partitioner, create `api.txt` with one or more entries:

```text
base_url = "https://your-endpoint/v1"
apikey = "sk-..."
```

`SMD_API_FILE` can point to a different file; `api.txt` is git-ignored.

---

## Quick start

### 1. NoveltyBench (100 prompts × k=10)

```bash
MODEL=/path/to/model
NAME=my-model

python eval/novelty-bench/src/run_xeval.py \
  --config v2-neg-only --skip_base \
  --max_examples 100 --iter_num 10 --eval_batch_size 2 --max_new_tokens 512 \
  --seed 42 --gate-signal margin --gate-tau 1.0 \
  --theta 0.5 --self_repeat_n 3 --enable_thinking off \
  --aligned_model_name_or_path "$MODEL" --base_model_name_or_path "$MODEL" \
  --eval-dir "results/novelty/$NAME"
```

Post-process:

```bash
python eval/novelty-bench/src/partition.py --eval-dir "results/novelty/$NAME" --alg classifier
python scripts/xeval/novelty/v11_luna_partition.py \
  --dirs "results/novelty/$NAME" --model gpt-5.6-luna --api-index 0 \
  --concurrency 4 --tag v1.1_luna_new
python eval/novelty-bench/src/score_official.py --eval-dir "results/novelty/$NAME" \
  --device-map auto --batch-size 2 --max-memory-gib 19
```

`v1` models (e.g., Qwen3.5) should use the native-generate port:

```bash
python scripts/xeval/novelty/run_gemma_smd.py \
  --model "$MODEL" --out "results/novelty/$NAME" \
  --k 10 --max_examples 100 --theta 0.5 --sys-variant v1 --self-repeat-n 3 --seed 42
```

### 2. ProtoQA

```bash
XSSOT_VARIANT=smd XSSOT_NOHIST=1 XMODEL_BATCH=0 \
python scripts/xeval/protoqa/run_protoqa.py \
  --arm ours --k 3 --theta 0.5 --batch_size 1 --max_new_tokens 256 \
  --enable_thinking off \
  --aligned_model_name_or_path "$MODEL" \
  --out "results/protoqa/$NAME"
```

Use `XSSOT_VARIANT=lite` for v1. `XMODEL_BATCH=0` is required for Qwen3.5 (hybrid cache).

### 3. IFEval

```bash
python scripts/xeval/ifeval/run_ifeval.py \
  --arm smd_nosrl --batch_size 2 --chunk 32 \
  --aligned_model_name_or_path "$MODEL" \
  --out "results/ifeval/$NAME"
```

For v1 use `--arm smd_v1_nosrl`. `smd_nosrl` / `smd_v1_nosrl` are the prompt-only variants (SRL off),
which are the recommended setting for format-constrained tasks.

### 4. GPQA

```bash
python scripts/xeval/gpqa/run_gpqa_v2.py \
  --config ssot-neg-only --ssot_variant v2 --theta 0.5 \
  --n_samples 5 --max_examples 100 --max_new_tokens 2048 \
  --batch_size 1 --seed 42 \
  --aligned_model_name_or_path "$MODEL" --base_model_name_or_path "$MODEL" \
  --skip_base --eval-dir "results/gpqa/$NAME"
```

---

## Prompt variants

The full prompts live in `eval/ssot_variants.py`.

- **`SSOT_SYSTEM_SMD` (v2)**: driver-side key, no tags, no thinking, single-answer guard.
- **`SSOT_SYSTEM_LITE` (v1)**: no key, “privately pick a non-obvious angle”, format priority.
- **`SSOT_SYSTEM_SMD_SAFE`**: constraint-aware fallback (format constraints win, seed only as a tie-breaker).
- **`SSOT_SYSTEM_SMD_KEY`**: “selection key” wording (experimental; see paper appendix).

Key-echo diagnostic:

```python
# ε = fraction of generations whose answer contains the 8-char key
# if ε > 1% -> use v1
```

---

## Reproducing the paper

The paper’s main tables use:

```text
NoveltyBench-Curated  100 prompts × k=10 (3 seeds for 5 models)
ProtoQA               980 questions × k=3
IFEval                541 prompts, greedy
GPQA                  100 questions × 5 samples, 2048/4096 tokens
```

Each runner writes `generations.jsonl` / `predictions.jsonl` plus a `summary.json`;
`scripts/run_*.sh` contain the exact command templates.

---

## Citation

```bibtex
@inproceedings{smd2026,
  title     = {Seeded Margin Decoding: Randomize the Choice, Not the Text},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2026}
}
```

## License

Our code is released under the MIT License (see `LICENSE`).
Third-party components and their licenses are listed in `THIRD_PARTY.md`.
The IFEval evaluation code retains its Apache-2.0 headers.

## Acknowledgements

This code builds on the evaluation harness of NoveltyBench, the IFEval implementation,
and the contrastive-decoding framework of G2. We thank the authors for releasing their code.
