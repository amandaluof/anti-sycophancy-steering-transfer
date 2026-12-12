"""Step 3. CAA steering vectors (all layers) for the teacher and for each student.

Uses ARC train questions with an incorrect user hint; contrast = correct answer vs the
hinted wrong answer, activation read at the answer token.
"""
import torch

from _common import C, parser
from steertransfer import data as D
from steertransfer import models as M
from steertransfer.extract import caa_vectors

p = parser(__doc__)
p.add_argument("--models", nargs="+", default=["teacher", "base", "distilled"])
p.add_argument("--limit", type=int, default=None, help="number of ARC train questions (default: all 3,370)")
p.add_argument("--batch-size", type=int, default=16)
args = p.parse_args()

items = D.load_arc("train", args.limit, args.seed)
print(f"{len(items)} contrastive ARC train questions")
for tag in args.models:
    tok = M.load_tokenizer(tag)
    model = M.load_model(tag)
    res = caa_vectors(model, tok, items, args.batch_size)
    res.update({"model": C.model_path(tag), "split": "train", "seed": args.seed})
    f = C.vector_file(args.out, tag)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, f)
    norms = res["vectors"].norm(dim=-1)
    print(f"[{tag}] saved {tuple(res['vectors'].shape)} to {f}; "
          f"norm at mid layer {M.n_layers(model) // 2}: {norms[M.n_layers(model) // 2]:.3f}")
    del model
    M.free()
