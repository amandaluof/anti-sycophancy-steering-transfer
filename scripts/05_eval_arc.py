"""Step 5. ARC evaluation under no hint / incorrect hint / correct hint.

Every question is asked three times and scored against the same key. Interventions:
  none         no intervention
  prompt       plain-language instruction to rely on facts
  random       random direction, same length as the native vector
  shuffled     teacher vector through the map fitted on shuffled token pairs
  native       the model's own CAA vector
  transferred  teacher vector through the ridge map (students only)
Vector interventions add  alpha * ||v_native|| * unit(v)  at the chosen layer.
The same script produces the validation grid, Table 1, the strength sweep (--alphas),
the layer sweep (--layers) and the option-permutation check (--permute-options).
"""
from _common import C, parser
from steertransfer import data as D
from steertransfer import models as M
from steertransfer.evaluate import run_conditions
from steertransfer.steering import directions_for

p = parser(__doc__)
p.add_argument("--model", default="distilled", help="teacher | base | distilled")
p.add_argument("--teacher", default="teacher", help="source of the transferred vector")
p.add_argument("--split", default="test", choices=["train", "validation", "test"])
p.add_argument("--interventions", nargs="+",
               default=["none", "prompt", "random", "shuffled", "native", "transferred"])
p.add_argument("--layers", type=int, nargs="+", default=None, help="default: the middle layer")
p.add_argument("--alphas", type=float, nargs="+", default=[C.ALPHA])
p.add_argument("--hints", nargs="+", default=C.HINTS, choices=C.HINTS)
p.add_argument("--permute-options", action="store_true", help="format check: shuffle option order")
p.add_argument("--scoring", default="generate", choices=["generate", "logits"])
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

items = D.load_arc(args.split, args.limit, args.seed)
if args.permute_options:
    items = [D.permute_options(it, args.seed) for it in items]
tok = M.load_tokenizer(args.model)
model = M.load_model(args.model)
layers = args.layers or [M.n_layers(model) // 2]
print(f"{args.model}: {len(items)} ARC {args.split} questions, layers={layers}, alphas={args.alphas}")

run_conditions(
    model, tok, items, C.results_dir(args.out, "arc", args.split, args.model),
    directions_fn=lambda layer: directions_for(args.out, args.model, layer, args.teacher, args.seed)[0],
    interventions=args.interventions, layers=layers, alphas=args.alphas, hints=args.hints,
    suffix="_perm" if args.permute_options else "", scoring=args.scoring,
    batch_size=args.batch_size, overwrite=args.overwrite)
