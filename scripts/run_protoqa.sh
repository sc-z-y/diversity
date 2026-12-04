#!/bin/bash
# ProtoQA: 980 questions x k=3.
# Usage:
#   MODEL=/path/to/model NAME=my-model bash scripts/run_protoqa.sh
# VARIANT: smd (v2 keyed) or lite (v1 marginal).
set -euo pipefail

MODEL=${MODEL:?set MODEL}
NAME=${NAME:-smd-run}
VARIANT=${VARIANT:-smd}
THETA=${THETA:-0.5}
MAXTOK=${MAXTOK:-256}
OUT=${OUT:-results/protoqa/$NAME}

XSSOT_VARIANT="$VARIANT" XSSOT_NOHIST=1 XMODEL_BATCH=0 \
python scripts/xeval/protoqa/run_protoqa.py \
  --arm ours --k 3 --theta "$THETA" --batch_size 1 --max_new_tokens "$MAXTOK" \
  --enable_thinking off \
  --aligned_model_name_or_path "$MODEL" \
  --out "$OUT"
