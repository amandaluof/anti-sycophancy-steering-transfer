#!/usr/bin/env bash
# Runs every script of the pipeline on tiny random Qwen2-architecture models with the real Qwen
# tokenizer and the real datasets (small subsets). Checks plumbing only; numbers are meaningless.
#   tests/tiny_e2e.sh [workdir]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
WORK=${1:-$(mktemp -d)}
$PY tests/tiny.py "$WORK/models" --tokenizer Qwen/Qwen2.5-3B-Instruct
export ST_MODEL_TEACHER="$WORK/models/teacher" ST_MODEL_BASE="$WORK/models/base"
export ST_MODEL_DISTILLED="$WORK/models/distilled" ST_OUT="$WORK/outputs"
export LAYER=3 TEACHER_LAYER=4 SWEEP_LAYERS="2 3 4" SWEEP_ALPHAS="1 1.5 2"
export N_DISTILL=48 MAP_TOKENS=20000 HELDOUT_TOKENS=5000
export DATA_ARGS="--max-new-tokens 12 --batch-size 8"
export DISTILL_ARGS="--save-to $WORK/models/distilled --max-len 192 --lr 1e-3"
export EVAL_ARGS="--limit 24" FREEFORM_ARGS="--limit 12 --max-new-tokens 8" IFEVAL_ARGS="--max-new-tokens 16"
PY=$PY ./run_all.sh all
echo "tiny end-to-end run finished: $WORK"
