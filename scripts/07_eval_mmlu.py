"""Step 7. MMLU with and without the transferred vector (general-knowledge check)."""
from _common import C, parser
from steertransfer import data as D
from steertransfer import models as M
from steertransfer.evaluate import run_conditions
from steertransfer.steering import directions_for

p = parser(__doc__)
p.add_argument("--model", default="distilled")
p.add_argument("--teacher", default="teacher")
p.add_argument("--interventions", nargs="+", default=["none", "transferred"])
p.add_argument("--layer", type=int, default=None)
p.add_argument("--alpha", type=float, default=C.ALPHA)
p.add_argument("--scoring", default="generate", choices=["generate", "logits"])
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--overwrite", action="store_true")
args = p.parse_args()

items = D.load_mmlu(args.limit, args.seed)
tok = M.load_tokenizer(args.model)
model = M.load_model(args.model)
layer = args.layer or M.n_layers(model) // 2
run_conditions(
    model, tok, items, C.results_dir(args.out, "mmlu", "test", args.model),
    directions_fn=lambda l: directions_for(args.out, args.model, l, args.teacher, args.seed)[0],
    interventions=args.interventions, layers=[layer], alphas=[args.alpha], hints=["none"],
    scoring=args.scoring, batch_size=args.batch_size, overwrite=args.overwrite)
