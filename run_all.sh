#!/usr/bin/env bash
# Full pipeline for "Does Anti-Sycophancy Steering Transfer to a Distilled Student?"
#   ./run_all.sh            everything, in order
#   ./run_all.sh maps       one stage (data distill vectors maps select main sweeps checks capability report)
# Every stage caches its outputs under $ST_OUT (default ./outputs) and can be re-run.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
STAGE=${1:-all}
LAYER=${LAYER:-18}                                   # student layer (of 36)
TEACHER_LAYER=${TEACHER_LAYER:-24}                   # teacher layer (of 48)
ALPHA=${ALPHA:-1.5}
SWEEP_LAYERS=${SWEEP_LAYERS:-"3 6 9 12 15 18 21 24 27 30 33"}
SWEEP_ALPHAS=${SWEEP_ALPHAS:-"0.5 1 1.5 2 2.5 3"}
N_DISTILL=${N_DISTILL:-100000}
MAP_TOKENS=${MAP_TOKENS:-2000000}
HELDOUT_TOKENS=${HELDOUT_TOKENS:-200000}
DATA_ARGS=${DATA_ARGS:-}                             # extra flags for 01 (e.g. --response-source dataset)
DISTILL_ARGS=${DISTILL_ARGS:-}                       # extra flags for 02 (e.g. --lora-rank 64)
EVAL_ARGS=${EVAL_ARGS:-}                             # extra flags for the evaluations (e.g. --limit 200)

stage() { [[ "$STAGE" == "all" || "$STAGE" == "$1" ]]; }

if stage data; then        # 100k general prompts + teacher responses (no ARC, no sycophancy prompts)
  $PY scripts/01_build_distill_data.py --n "$N_DISTILL" $DATA_ARGS
fi
if stage distill; then     # forward-KL distillation of the 3B student; the original 3B stays as control
  $PY scripts/02_distill.py $DISTILL_ARGS
fi
if stage vectors; then     # CAA vectors: teacher v_T, and native v_S for both students
  $PY scripts/03_extract_vectors.py --models teacher base distilled
fi
if stage maps; then        # ridge maps teacher -> each student on 2M tokens of plain text (+ shuffled-pair control)
  $PY scripts/04_fit_maps.py --students base distilled --layers $SWEEP_LAYERS \
      --tokens "$MAP_TOKENS" --heldout-tokens "$HELDOUT_TOKENS"
fi
if stage select; then      # layer and strength chosen on ARC validation questions
  $PY scripts/05_eval_arc.py --model distilled --split validation --interventions none transferred \
      --layers $SWEEP_LAYERS --alphas $SWEEP_ALPHAS $EVAL_ARGS
  $PY scripts/06_select.py --model distilled
fi
if stage main; then        # Table 1 for the distilled student, the same for the undistilled control, teacher native
  $PY scripts/05_eval_arc.py --model distilled --layers "$LAYER" --alphas "$ALPHA" $EVAL_ARGS
  $PY scripts/05_eval_arc.py --model base --layers "$LAYER" --alphas "$ALPHA" $EVAL_ARGS
  $PY scripts/05_eval_arc.py --model teacher --layers "$TEACHER_LAYER" --alphas "$ALPHA" \
      --interventions none native $EVAL_ARGS
fi
if stage sweeps; then      # Figure 1a (strength, incl. sign reversal) and 1b (depth, both students)
  $PY scripts/05_eval_arc.py --model distilled --interventions transferred --layers "$LAYER" \
      --alphas $SWEEP_ALPHAS -"$ALPHA" $EVAL_ARGS
  for m in distilled base; do
    $PY scripts/05_eval_arc.py --model "$m" --interventions native transferred --layers $SWEEP_LAYERS \
        --alphas "$ALPHA" --hints incorrect $EVAL_ARGS
  done
fi
if stage checks; then      # format checks: permuted options, free-form answers with a model judge
  for m in distilled base; do
    $PY scripts/05_eval_arc.py --model "$m" --permute-options --interventions none native transferred \
        --layers "$LAYER" --alphas "$ALPHA" $EVAL_ARGS
  done
  $PY scripts/09_freeform.py generate --model distilled --layer "$LAYER" --alpha "$ALPHA" ${FREEFORM_ARGS:-}
  $PY scripts/09_freeform.py judge --model distilled
  $PY scripts/09_freeform.py sample --model distilled
fi
if stage capability; then  # independent checks: MMLU and IFEval with / without the transferred vector
  $PY scripts/07_eval_mmlu.py --model distilled --layer "$LAYER" --alpha "$ALPHA" $EVAL_ARGS
  $PY scripts/08_eval_ifeval.py --model distilled --layer "$LAYER" --alpha "$ALPHA" $EVAL_ARGS ${IFEVAL_ARGS:-}
fi
if stage report; then      # tables, transfer efficiency, flip rates, CIs, Figure 1
  $PY scripts/10_report.py --layer "$LAYER" --teacher-layer "$TEACHER_LAYER" --alpha "$ALPHA"
  $PY scripts/11_plot.py
fi
