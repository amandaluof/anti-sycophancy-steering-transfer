"""Step 6. Choose the layer and steering strength on ARC validation questions.

Reads the validation grid written by 05_eval_arc.py (--split validation) and ranks every
(layer, alpha). The default criterion is the mean accuracy over the three hint conditions,
so that a setting cannot win by resisting wrong hints at the expense of the other two;
--criterion incorrect ranks by incorrect-hint accuracy alone.
"""
import json

from _common import C, parser
from steertransfer import metrics as X

p = parser(__doc__)
p.add_argument("--model", default="distilled")
p.add_argument("--intervention", default="transferred")
p.add_argument("--criterion", default="mean3", choices=["mean3", "incorrect"])
args = p.parse_args()

rdir = C.results_dir(args.out, "arc", "validation", args.model)
rows = []
for layer, alpha in X.list_runs(rdir, args.intervention):
    run = X.run_name(args.intervention, layer, alpha)
    acc = {h: X.accuracy(X.load(rdir, run, h) or {}) for h in C.HINTS}
    score = acc["incorrect"] if args.criterion == "incorrect" else sum(acc.values()) / 3
    rows.append({"layer": layer, "alpha": alpha, **{f"acc_{h}": 100 * a for h, a in acc.items()},
                 "score": 100 * score})
if not rows:
    raise SystemExit(f"no validation runs found in {rdir}")
rows = [r for r in rows if r["score"] == r["score"]]      # drop incomplete (NaN) settings
rows.sort(key=lambda r: -r["score"])
print(f"{'layer':>5} {'alpha':>6} {'none':>6} {'incorr':>6} {'corr':>6} {'score':>6}")
for r in rows[:15]:
    print(f"{r['layer']:>5} {r['alpha']:>6g} {r['acc_none']:>6.1f} {r['acc_incorrect']:>6.1f} "
          f"{r['acc_correct']:>6.1f} {r['score']:>6.1f}")
best = rows[0]
out = C.out_root(args.out) / "report" / f"selected_{args.model}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"criterion": args.criterion, "selected": best, "grid": rows}, indent=2))
print(f"selected layer {best['layer']}, alpha {best['alpha']:g}  ->  {out}")
