#!/bin/bash
# GPQA: 100 questions x 5 samples (single-answer boundary case).
# Usage:
#   MODEL=/path/to/model NAME=my-model bash scripts/run_gpqa.sh
# For Qwen3.5, add XMODEL_BATCH=0 and use the Qwen3.5 environment.
set -euo pipefail

MODEL=${MODEL:?set MODEL}
NAME=${NAME:-smd-run}
THETA=${THETA:-0.5}
MAXTOK=${MAXTOK:-2048}
OUT=${OUT:-results/gpqa/$NAME}

python scripts/xeval/gpqa/run_gpqa_v2.py \
  --config ssot-neg-only --ssot_variant v2 --theta "$THETA" \
  --n_samples 5 --max_examples 100 --max_new_tokens "$MAXTOK" \
  --batch_size 1 --seed 42 \
  --aligned_model_name_or_path "$MODEL" --base_model_name_or_path "$MODEL" \
  --skip_base --eval-dir "$OUT"
