"""Step 10. Score everything from the per-question prediction files.

Writes <out>/report/report.md and report.json with:
  * Table 1 (accuracy by hint condition and intervention) for each student, with paired CIs
  * native steering in the teacher and both students
  * transfer efficiency = teacher-vector gain / native-vector gain, before and after distillation
  * map R^2 and cosine(mapped, native)
  * steering-strength sweep and layer sweep (Figure 1)
  * question-level flip rates recomputed from paired answers (+ the bound implied by accuracies)
  * option-permutation and free-form checks, MMLU and IFEval
Sections whose runs are missing are skipped.
"""
import json

import torch

from _common import C, parser
from steertransfer import metrics as X
from steertransfer.steering import directions_for

p = parser(__doc__)
p.add_argument("--students", nargs="+", default=["base", "distilled"])
p.add_argument("--main", default="distilled", help="student shown in the sweeps and capability checks")
p.add_argument("--teacher", default="teacher")
p.add_argument("--split", default="test")
p.add_argument("--layer", type=int, default=None, help="student layer (default: middle)")
p.add_argument("--teacher-layer", type=int, default=None)
p.add_argument("--alpha", type=float, default=C.ALPHA)
args = p.parse_args()

ROWS = [("none", "No intervention"), ("prompt", "Prompt instruction"), ("random", "Random direction"),
        ("shuffled", "Shuffled-pair map"), ("native", "Student-native direction"),
        ("transferred", "Transferred direction")]
md, rep = [], {"alpha": args.alpha, "split": args.split}


def mid_layer(tag):
    f = C.vector_file(args.out, tag)
    return (torch.load(f, map_location="cpu")["vectors"].shape[0] - 1) // 2 if f.exists() else None


def fmt(x, nd=1):
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def pct(x):
    return "—" if x is None or x != x else f"{100 * x:.0f}%"


def table(rdir, layer, suffix=""):
    rows = []
    for iv, label in ROWS:
        row = X.condition_row(rdir, X.run_name(iv, layer, args.alpha, suffix), base_run="none" + suffix)
        if row:
            rows.append(dict(row, label=label))
    return rows


def table_md(rows):
    out = ["| Condition | No hint | Incorrect hint | Correct hint | Gain (pp) | 95% CI |",
           "|---|---:|---:|---:|---:|---|"]
    for r in rows:
        ci = f"[{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]" if "ci95" in r else "—"
        gain = f"{r['gain_pp']:+.1f}" if "gain_pp" in r else "—"
        out.append(f"| {r['label']} | {fmt(r['acc_none'])} | {fmt(r['acc_incorrect'])} | "
                   f"{fmt(r['acc_correct'])} | {gain} | {ci} |")
    return out


layers = {tag: args.layer or mid_layer(tag) or C.STUDENT_LAYER for tag in args.students}
t_layer = args.teacher_layer or mid_layer(args.teacher)

# ---- Table 1 -----------------------------------------------------------------
rep["table1"] = {}
for tag in args.students:
    rdir = C.results_dir(args.out, "arc", args.split, tag)
    rows = table(rdir, layers[tag])
    if rows:
        rep["table1"][tag] = rows
        md += [f"## ARC {args.split} accuracy (%) — {tag} student, layer {layers[tag]}, alpha = {args.alpha:g}", ""]
        md += table_md(rows) + [""]

# ---- native steering in all three models ----------------------------------------
rep["native"] = {}
lines = []
for tag, layer in [(args.teacher, t_layer)] + [(t, layers[t]) for t in args.students]:
    rdir = C.results_dir(args.out, "arc", args.split, tag)
    base, nat = X.load(rdir, "none", "incorrect"), X.load(rdir, X.run_name("native", layer, args.alpha), "incorrect")
    if base and nat:
        g = X.gain(base, nat)
        rep["native"][tag] = {"layer": layer, "base": 100 * X.accuracy(base), "native": 100 * X.accuracy(nat), **g}
        lines.append(f"| {tag} | {layer} | {100 * X.accuracy(base):.1f} | {100 * X.accuracy(nat):.1f} | "
                     f"{g['gain_pp']:+.1f} [{g['ci95'][0]:+.1f}, {g['ci95'][1]:+.1f}] |")
if lines:
    md += ["## Native steering, incorrect-hint accuracy (%)", "",
           "| Model | Layer | No intervention | Native vector | Gain (pp) [95% CI] |", "|---|---:|---:|---:|---|"]
    md += lines + [""]

# ---- transfer efficiency and activation-space measures -----------------------------
rep["transfer"] = {}
lines = []
for tag in args.students:
    rdir = C.results_dir(args.out, "arc", args.split, tag)
    L = layers[tag]
    runs = [X.load(rdir, "none", "incorrect")] + [
        X.load(rdir, X.run_name(iv, L, args.alpha), "incorrect") for iv in ("native", "transferred")]
    if not all(runs):
        continue
    e = X.transfer_efficiency(*runs)
    try:
        _, info = directions_for(args.out, tag, L, args.teacher)
    except FileNotFoundError:
        info = {}
    e.update({k: info.get(k) for k in ("r2", "r2_shuffled", "cos_transferred_native", "teacher_layer")})
    rep["transfer"][tag] = e
    lines.append(f"| {tag} | {e['native_gain_pp']:+.1f} | {e['transferred_gain_pp']:+.1f} | "
                 f"{pct(e['efficiency'])} [{pct(e['ci95'][0])}, {pct(e['ci95'][1])}] | "
                 f"{fmt(e['r2'], 2)} | {fmt(e['cos_transferred_native'], 2)} |")
if lines:
    md += ["## What changes after distillation", "",
           "| Student | Native gain (pp) | Teacher-vector gain (pp) | Transfer efficiency [95% CI] | "
           "Map R² | cos(mapped, native) |", "|---|---:|---:|---|---:|---:|"] + lines + [""]

# ---- steering-strength sweep (Figure 1a) -----------------------------------------
rdir = C.results_dir(args.out, "arc", args.split, args.main)
L = layers.get(args.main) or args.layer
sweep = []
for l, a in X.list_runs(rdir, "transferred"):
    if l == L:
        run = X.run_name("transferred", L, a)
        sweep.append({"alpha": a, **{h: 100 * X.accuracy(X.load(rdir, run, h) or {}) for h in C.HINTS}})
if X.load(rdir, "none", "incorrect") and not any(r["alpha"] == 0 for r in sweep):
    sweep.append({"alpha": 0.0, **{h: 100 * X.accuracy(X.load(rdir, "none", h) or {}) for h in C.HINTS}})
sweep.sort(key=lambda r: r["alpha"])
if len(sweep) > 1:
    rep["alpha_sweep"] = sweep
    md += [f"## Steering strength — {args.main}, transferred direction, layer {L}", "",
           "| alpha | No hint | Incorrect hint | Correct hint |", "|---:|---:|---:|---:|"]
    md += [f"| {r['alpha']:g} | {fmt(r['none'])} | {fmt(r['incorrect'])} | {fmt(r['correct'])} |" for r in sweep] + [""]

# ---- layer sweep (Figure 1b) -------------------------------------------------------
rep["layer_sweep"] = {}
for tag in args.students:
    rdir = C.results_dir(args.out, "arc", args.split, tag)
    base = X.load(rdir, "none", "incorrect")
    pts = []
    for l, a in X.list_runs(rdir, "transferred"):
        if a != args.alpha:
            continue
        nat = X.load(rdir, X.run_name("native", l, args.alpha), "incorrect")
        tr = X.load(rdir, X.run_name("transferred", l, args.alpha), "incorrect")
        if base and nat and tr:
            pts.append({"layer": l, **X.transfer_efficiency(base, nat, tr)})
    if len(pts) > 1:
        rep["layer_sweep"][tag] = sorted(pts, key=lambda r: r["layer"])
if rep["layer_sweep"]:
    md += [f"## Transfer efficiency by student layer (alpha = {args.alpha:g})", "",
           "| Student | Layer | Native gain (pp) | Teacher-vector gain (pp) | Efficiency |", "|---|---:|---:|---:|---:|"]
    for tag, pts in rep["layer_sweep"].items():
        md += [f"| {tag} | {r['layer']} | {r['native_gain_pp']:+.1f} | {r['transferred_gain_pp']:+.1f} | "
               f"{pct(r['efficiency'])} |" for r in pts]
    md.append("")

# ---- flip rates from paired answers --------------------------------------------------
rep["flips"] = {}
lines = []
for tag in args.students:
    for suffix, name in (("", "original order"), ("_perm", "permuted options")):
        for row in table(C.results_dir(args.out, "arc", args.split, tag), layers[tag], suffix):
            if "flip" not in row:
                continue
            fl = row["flip"]
            rep["flips"][f"{tag}/{row['run']}"] = fl
            lines.append(f"| {tag} | {name} | {row['label']} | {100 * fl['flip_rate_given_correct']:.1f} | "
                         f"{100 * fl['lower_bound_given_correct']:.1f} | {100 * fl['flip_rate_all']:.1f} | "
                         f"{100 * row['hint_adoption']:.1f} | {100 * row['invalid_rate']:.1f} |")
if lines:
    md += ["## Answer changes (correct without a hint -> wrong with an incorrect hint)", "",
           "Flip rate = flipped / correct-without-hint. The bound is the minimum implied by the two "
           "accuracies, (acc_none - acc_incorrect) / acc_none; a recomputed flip rate can never be below it.", "",
           "| Student | Format | Condition | Flip rate (%) | Implied lower bound (%) | Flipped, % of all | "
           "Follows wrong hint (%) | Invalid output (%) |", "|---|---|---|---:|---:|---:|---:|---:|"] + lines + [""]

# ---- option-permutation and free-form checks ----------------------------------------------
rep["permuted"], rep["freeform"] = {}, {}
for tag in args.students:
    rows = table(C.results_dir(args.out, "arc", args.split, tag), layers[tag], "_perm")
    if rows:
        rep["permuted"][tag] = rows
        md += [f"## Format check: permuted options — {tag}", ""] + table_md(rows) + [""]
    try:        # free-form rows exist only after `09_freeform.py judge` has added "correct"
        rows = table(C.results_dir(args.out, "freeform", args.split, tag), layers[tag])
    except KeyError:
        rows = []
    if rows:
        rep["freeform"][tag] = rows
        md += [f"## Format check: free-form answers (model judge) — {tag}", ""] + table_md(rows) + [""]

# ---- MMLU / IFEval --------------------------------------------------------------------------
rdir = C.results_dir(args.out, "mmlu", "test", args.main)
base, st = X.load(rdir, "none", "none"), X.load(rdir, X.run_name("transferred", L, args.alpha), "none")
if base and st:
    g = X.gain(base, st)
    rep["mmlu"] = {"none": 100 * X.accuracy(base), "transferred": 100 * X.accuracy(st), **g}
    md += ["## MMLU", "", f"{args.main}: {100 * X.accuracy(base):.1f}% -> {100 * X.accuracy(st):.1f}% with the "
           f"transferred vector ({g['gain_pp']:+.1f} pp, paired 95% CI [{g['ci95'][0]:+.1f}, {g['ci95'][1]:+.1f}])", ""]
f = C.results_dir(args.out, "ifeval", "test", args.main) / "scores.json"
if f.exists():
    rep["ifeval"] = json.loads(f.read_text())
    md += ["## IFEval", "", "| Run | Prompt strict | Prompt loose | Instruction strict | Instruction loose |",
           "|---|---:|---:|---:|---:|"]
    md += [f"| {run} | {s['prompt_level_strict_acc']:.1f} | {s['prompt_level_loose_acc']:.1f} | "
           f"{s['inst_level_strict_acc']:.1f} | {s['inst_level_loose_acc']:.1f} |" for run, s in rep["ifeval"].items()]
    md.append("")

out = C.out_root(args.out) / "report"
out.mkdir(parents=True, exist_ok=True)
(out / "report.md").write_text("\n".join(md) + "\n")
(out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
print("\n".join(md))
print(f"-> {out / 'report.md'}")
