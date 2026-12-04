#!/bin/bash
# IFEval: 541 prompts, greedy.
# Usage:
#   MODEL=/path/to/model NAME=my-model THINK=off bash scripts/run_ifeval.sh
# ARM: smd_nosrl (v2 prompt-only), smd_v1_nosrl (v1 prompt-only),
#      smd (v2 + SRL), smd_v1 (v1 + SRL), smd_safe, smd_key.
# THINK=off is required for Qwen3 / Qwen3.5; leave auto for Llama / OLMo.
# For Qwen3.5, run with the Qwen3.5 environment and XMODEL_BATCH=0.
set -euo pipefail

MODEL=${MODEL:?set MODEL}
NAME=${NAME:-smd-run}
ARM=${ARM:-smd_nosrl}
BATCH=${BATCH:-2}
THINK=${THINK:-auto}
OUT=${OUT:-results/ifeval/$NAME}

EXTRA=""
[ "$THINK" = "off" ] && EXTRA="--enable_thinking off"

python scripts/xeval/ifeval/run_ifeval.py \
  --arm "$ARM" --batch_size "$BATCH" --chunk 32 $EXTRA \
  --aligned_model_name_or_path "$MODEL" \
  --out "$OUT"
