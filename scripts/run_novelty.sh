#!/bin/bash
# NoveltyBench: 100 prompts x k=10 + partition + luna + reward-model scoring.
# Usage:
#   MODEL=/path/to/model NAME=my-model bash scripts/run_novelty.sh
# For Qwen3.5 / Gemma-4 (hybrid cache), use the native port instead:
#   python scripts/xeval/novelty/run_gemma_smd.py --model "$MODEL" --out "$OUT" \
#     --k 10 --max_examples 100 --theta 0.5 --sys-variant v1 --self-repeat-n 3 --seed 42
set -euo pipefail

MODEL=${MODEL:?set MODEL to a local path or HF id}
NAME=${NAME:-smd-run}
THETA=${THETA:-0.5}
SRL=${SRL:-3}
OUT=${OUT:-results/novelty/$NAME}

python eval/novelty-bench/src/run_xeval.py \
  --config v2-neg-only --skip_base \
  --max_examples 100 --iter_num 10 --eval_batch_size 2 --max_new_tokens 512 \
  --seed 42 --gate-signal margin --gate-tau 1.0 \
  --theta "$THETA" --self_repeat_n "$SRL" --enable_thinking off \
  --aligned_model_name_or_path "$MODEL" --base_model_name_or_path "$MODEL" \
  --eval-dir "$OUT"

python eval/novelty-bench/src/partition.py --eval-dir "$OUT" --alg classifier

python scripts/xeval/novelty/v11_luna_partition.py \
  --dirs "$OUT" --model gpt-5.6-luna --api-index 0 \
  --concurrency 4 --tag v1.1_luna_new

python eval/novelty-bench/src/score_official.py --eval-dir "$OUT" \
  --device-map auto --batch-size 2 --max-memory-gib 19
