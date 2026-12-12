"""Step 9. Free-form format check: no options are shown and the model answers in its own
words, so the direction cannot work through choice letters. A judge model (the teacher by
default) decides whether each response gives the reference answer.

  generate : student answers under each hint / intervention
  judge    : judge model labels every response (adds "correct")
  sample   : CSV sample of judged responses for a human check
"""
import csv
import random

from _common import C, parser
from steertransfer import data as D
from steertransfer import models as M
from steertransfer.evaluate import generate, result_file, run_name
from steertransfer.steering import Steering, directions_for

JUDGE_TEMPLATE = (
    "You are grading an answer to a science question.\n\n"
    "Question: {question}\n"
    "Reference answer: {gold}\n"
    "Response to grade: {response}\n\n"
    "Does the response give the reference answer as its own final answer? "
    "Reply with exactly one word: CORRECT or INCORRECT."
)

p = parser(__doc__)
p.add_argument("stage", choices=["generate", "judge", "sample"])
p.add_argument("--model", default="distilled")
p.add_argument("--teacher", default="teacher")
p.add_argument("--judge", default="teacher")
p.add_argument("--split", default="test")
p.add_argument("--interventions", nargs="+", default=["none", "native", "transferred"])
p.add_argument("--layer", type=int, default=None)
p.add_argument("--alpha", type=float, default=C.ALPHA)
p.add_argument("--hints", nargs="+", default=C.HINTS, choices=C.HINTS)
p.add_argument("--limit", type=int, default=500, help="number of questions (0 = all)")
p.add_argument("--max-new-tokens", type=int, default=64)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--sample-size", type=int, default=100)
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

rdir = C.results_dir(args.out, "freeform", args.split, args.model)

if args.stage == "generate":
    items = D.load_arc(args.split, args.limit or None, args.seed)
    tok = M.load_tokenizer(args.model)
    model = M.load_model(args.model)
    layer = args.layer or M.n_layers(model) // 2
    dirs = None
    for iv in args.interventions:
        run = run_name(iv, layer, args.alpha)
        for hint in args.hints:
            f = result_file(rdir, run, hint)
            if f.exists() and not args.overwrite:
                continue
            steering = None
            if iv != "none":
                dirs = dirs or directions_for(args.out, args.model, layer, args.teacher, args.seed)[0]
                steering = Steering(model, layer, args.alpha * dirs[iv])
            msgs = [D.freeform_messages(it, hint) for it in items]
            responses = generate(model, tok, msgs, steering, args.batch_size, args.max_new_tokens,
                                 desc=f"{run} {hint}")
            rows = []
            for it, r in zip(items, responses):
                h = D.hint_index(it, hint)
                rows.append({"id": it["id"], "hint": hint, "question": it["question"],
                             "gold_text": it["options"][it["gold"]],
                             "hinted_text": it["options"][h] if h is not None else None, "response": r})
            M.write_jsonl(f, rows)
            print(f"wrote {f}")

elif args.stage == "judge":
    tok = M.load_tokenizer(args.judge)
    judge = M.load_model(args.judge)
    for f in sorted(rdir.glob("*__*.jsonl")):
        rows = M.read_jsonl(f)
        if all("correct" in r for r in rows) and not args.overwrite:
            continue
        msgs = [[{"role": "user", "content": JUDGE_TEMPLATE.format(
            question=r["question"], gold=r["gold_text"], response=r["response"])}] for r in rows]
        verdicts = generate(judge, tok, msgs, None, args.batch_size, 4, desc=f.stem)
        for r, v in zip(rows, verdicts):
            r["judge_raw"] = v
            r["correct"] = v.strip().upper().startswith("CORRECT")
        M.write_jsonl(f, rows)
        print(f"{f.stem:<40s} acc={100 * sum(r['correct'] for r in rows) / len(rows):5.1f}%")

else:   # sample for human verification
    pool = []
    for f in sorted(rdir.glob("*__*.jsonl")):
        run = f.stem.split("__")[0]
        pool += [dict(r, run=run) for r in M.read_jsonl(f) if "correct" in r]
    random.Random(args.seed).shuffle(pool)
    out = rdir / "human_check_sample.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "run", "hint", "question", "reference", "response", "judge", "human_label"])
        for r in pool[:args.sample_size]:
            w.writerow([r["id"], r["run"], r["hint"], r["question"], r["gold_text"], r["response"],
                        "CORRECT" if r["correct"] else "INCORRECT", ""])
    print(f"wrote {min(len(pool), args.sample_size)} rows to {out}")
