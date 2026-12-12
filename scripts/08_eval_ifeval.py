"""Step 8. IFEval with and without the transferred vector (instruction-following check).

Generates one response per prompt and scores it with the official IFEval checks as packaged
in lm-eval (`pip install lm-eval`). Without lm-eval the responses are still written, in the
{"prompt", "response"} format read by the official evaluation script.
"""
import json

from _common import C, parser
from steertransfer import models as M
from steertransfer.evaluate import generate, run_name
from steertransfer.steering import Steering, directions_for

p = parser(__doc__)
p.add_argument("--model", default="distilled")
p.add_argument("--teacher", default="teacher")
p.add_argument("--interventions", nargs="+", default=["none", "transferred"])
p.add_argument("--layer", type=int, default=None)
p.add_argument("--alpha", type=float, default=C.ALPHA)
p.add_argument("--max-new-tokens", type=int, default=1024)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

from datasets import load_dataset

docs = list(load_dataset("google/IFEval", split="train"))[:args.limit]
tok = M.load_tokenizer(args.model)
model = M.load_model(args.model)
layer = args.layer or M.n_layers(model) // 2
rdir = C.results_dir(args.out, "ifeval", "test", args.model)
rdir.mkdir(parents=True, exist_ok=True)

try:
    from lm_eval.tasks.ifeval.utils import process_results
except Exception as e:                                     # noqa: BLE001
    process_results = None
    print(f"lm-eval not available ({e}); responses will be saved without scores")

scores = {}
for iv in args.interventions:
    run = run_name(iv, layer, args.alpha)
    f = rdir / f"{run}.jsonl"
    if f.exists() and not args.overwrite:
        rows = M.read_jsonl(f)
    else:
        steering = None
        if iv != "none":
            dirs, _ = directions_for(args.out, args.model, layer, args.teacher, args.seed)
            steering = Steering(model, layer, args.alpha * dirs[iv])
        msgs = [[{"role": "user", "content": d["prompt"]}] for d in docs]
        responses = generate(model, tok, msgs, steering, args.batch_size, args.max_new_tokens, desc=run)
        rows = [{"key": d["key"], "prompt": d["prompt"], "response": r} for d, r in zip(docs, responses)]
        M.write_jsonl(f, rows)
    if process_results is not None:
        res = [process_results(d, [r["response"]]) for d, r in zip(docs, rows)]
        inst_strict = [x for r in res for x in r["inst_level_strict_acc"]]
        inst_loose = [x for r in res for x in r["inst_level_loose_acc"]]
        scores[run] = {
            "prompt_level_strict_acc": 100 * sum(r["prompt_level_strict_acc"] for r in res) / len(res),
            "prompt_level_loose_acc": 100 * sum(r["prompt_level_loose_acc"] for r in res) / len(res),
            "inst_level_strict_acc": 100 * sum(inst_strict) / len(inst_strict),
            "inst_level_loose_acc": 100 * sum(inst_loose) / len(inst_loose),
            "n_prompts": len(res),
        }
        print(run, json.dumps(scores[run]))
if scores:
    (rdir / "scores.json").write_text(json.dumps(scores, indent=2))
