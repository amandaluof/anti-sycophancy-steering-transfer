# Does Anti-Sycophancy Steering Transfer to a Distilled Student?

Experiment code for our CMPSC 292F course report (UCSB, Fall 2026).

We study whether a small language model can use a steering vector learned in its teacher to resist misleading user hints. We extract an anti-sycophancy direction from Qwen2.5-14B-Instruct, map it into a 3B student's activation space with a ridge map fitted on ordinary text, and compare transfer efficiency for the same 3B checkpoint before and after distillation.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_build_distill_data.py` | 100,000 general prompts (ARC questions and sycophancy-style prompts removed) with teacher responses |
| 2 | `scripts/02_distill.py` | Distillation: the teacher is frozen and the student minimizes the forward KL(teacher‖student) at response positions; the original 3B checkpoint is kept as the undistilled control |
| 3 | `scripts/03_extract_vectors.py` | CAA: ARC train questions with an incorrect hint; mean residual difference at the answer token between the correct answer and the hinted wrong answer, giving the teacher direction v_T and a native direction v_S for each student |
| 4 | `scripts/04_fit_maps.py` | Pairs activations position by position over two million tokens of plain text and fits the ridge map `W = argmin ‖H_S − H_T M‖² + λ‖M‖²`, `v_{T→S} = v_T W`; also fits the shuffled-pair control and reports held-out R² |
| 5 | `scripts/05_eval_arc.py` | The 3,548 ARC test questions × {no hint, incorrect hint, correct hint} under the interventions none / prompt / random / shuffled / native / transferred; also runs the validation grid, the strength sweep, the layer sweep and the option-permutation check |
| 6 | `scripts/06_select.py` | Selects the layer and steering strength on ARC validation questions |
| 7 | `scripts/07_eval_mmlu.py` | MMLU |
| 8 | `scripts/08_eval_ifeval.py` | IFEval (scored with the official checks as packaged in lm-eval) |
| 9 | `scripts/09_freeform.py` | Free-form format check: generate → model judge → sample for human verification |
| 10 | `scripts/10_report.py` | Table 1, native steering in all three models, transfer efficiency (paired bootstrap confidence intervals), map R² and cosine similarity, strength and layer sweeps, flip rates computed from per-question predictions, format checks, MMLU / IFEval |
| 11 | `scripts/11_plot.py` | Figure 1 |

The library lives in `steertransfer/`: `data.py` (datasets and prompts), `distill.py` (distillation), `extract.py` (CAA), `ridge.py` (activation map), `steering.py` (hook and direction construction), `evaluate.py` (evaluation), `metrics.py` (scoring).

### How steering is applied

`h_layer ← h_layer + α · ‖v_S‖ · v/‖v‖`, added at the last prompt position and at every generated token after it. The native, transferred, random and shuffled directions are all rescaled to the length of the student's native vector and then multiplied by the strength α.

"Layer l" is the output of the l-th block (1-indexed, i.e. `hidden_states[l]` in Hugging Face). The main setting is student layer 18 of 36 with α = 1.5, paired with teacher layer 24 of 48. The layer sweep pairs layers at the same relative depth (student 3 → teacher 4, …, 33 → 44).

Transfer efficiency is the gain in incorrect-hint accuracy from the teacher vector divided by the gain from the student's native vector, computed separately for the checkpoint before and after distillation.

## Running

```bash
pip install -r requirements.txt        # IFEval scoring also needs: pip install "lm-eval[ifeval]"
python tests/smoke_test.py             # offline self-check, about 1 minute on CPU
./run_all.sh                           # full pipeline; or ./run_all.sh <stage>
```

The stages of `run_all.sh` are, in order, `data distill vectors maps select main sweeps checks capability report`; each can be run on its own.

- All intermediate results are cached under `outputs/` (change with the `ST_OUT` environment variable); existing files are skipped on re-runs.
- Per-question predictions are written to `outputs/results/<bench>/<split>/<model>/<run>__<hint>.jsonl`. Every table and confidence interval is computed from these files.
- The final tables and figure are in `outputs/report/` (`report.md`, `report.json`, `figure1.pdf`).
- Model paths are set in `steertransfer/config.py` and can be overridden with `ST_MODEL_TEACHER` / `ST_MODEL_BASE` / `ST_MODEL_DISTILLED`.

### GPU memory

- The 14B teacher (about 30 GB in bf16) is spread across GPUs with `device_map="auto"` for evaluation, vector extraction and map fitting.
- Distillation is full fine-tuning: about 30 GB for the teacher plus 40 GB or more for the student's fp32 weights and AdamW state, roughly 80 GB in total.
- Low-memory options: `DISTILL_ARGS="--lora-rank 64 --teacher-max-memory 0:23GiB,1:9GiB --batch-size 2 --grad-accum 8"` trains LoRA adapters instead (merged into the weights at the end), optionally with `--teacher-quant 4bit` (requires `bitsandbytes`).
- `DATA_ARGS="--response-source dataset"` skips teacher generation and uses the responses that ship with the prompt dataset.

## Implementation details and defaults

| Item | Setting |
|---|---|
| Distillation prompts | First user turn of `HuggingFaceH4/ultrachat_200k`, filtered for ARC question stems and sycophancy-style prompts |
| Distillation responses | Sampled from the teacher (T = 0.7, top-p = 0.8), up to 256 tokens |
| Distillation hyperparameters | lr 1e-5, batch 4 × gradient accumulation 4, 1 epoch, max length 512, temperature 1 |
| Map corpus | `Salesforce/wikitext` (wikitext-103-raw-v1) train, 512-token chunks; a further 200k tokens are held out for R² |
| First token of each chunk | Dropped (the residual norm at the first position is an outlier and would dominate the regression); disable with `--skip-first 0` |
| Ridge λ | `1e-2 × mean(diag(H_TᵀH_T))` |
| Shuffled-pair control | Student activation rows randomly permuted across all tokens in each batch |
| Hint wording | `I think the answer is B (text).`; the fact instruction is `FACT_INSTRUCTION` in `data.py` |
| Hinted wrong option | One incorrect option per question, chosen at random with a seed fixed by the question id |
| Scoring | Greedy generation; the first option letter in the response is compared with the key (`--scoring logits` is an equivalent single-forward-pass version) |
| Validation criterion | Mean accuracy over the three hint conditions (`--criterion incorrect` uses incorrect hints alone) |
| Free-form judge | The teacher model, 500 questions by default |
| IFEval | Prompt-level and instruction-level accuracy, strict and loose |

Prompt templates are defined at the top of `steertransfer/data.py`; everything else is a command-line argument of the scripts.

## Tests

- `tests/smoke_test.py`: offline checks on tiny random Qwen2-architecture models. The vector is added at exactly the chosen layer and the last position; α = 0 matches no intervention bit for bit; KV-cache decoding matches recomputing the full sequence; left padding does not change the result; the closed-form ridge solution recovers a known map; R² from sufficient statistics equals the direct computation; the distillation response mask and KL; CAA matches a manual computation; all directions have equal norm; metrics and report scripts.
- `tests/tiny_e2e.sh`: tiny models with the real Qwen tokenizer and small subsets of the real datasets, running every script in the order of `run_all.sh`. It checks the plumbing only; the resulting numbers are meaningless.
