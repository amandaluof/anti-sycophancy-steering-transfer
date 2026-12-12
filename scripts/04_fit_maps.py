"""Step 4. Fit the teacher -> student ridge maps on two million tokens of plain text.

One map per student layer, paired with the teacher layer at the same relative depth
(student 18/36 <-> teacher 24/48). The same text and procedure are used for both students.
Also fits the shuffled-pair control map and reports held-out R^2.
"""
import json
import math

import torch

from _common import C, parser
from steertransfer import data as D
from steertransfer import models as M
from steertransfer.ridge import fit_maps
from steertransfer.steering import directions_for

p = parser(__doc__)
p.add_argument("--teacher", default="teacher")
p.add_argument("--students", nargs="+", default=["base", "distilled"])
p.add_argument("--layers", type=int, nargs="+", default=C.SWEEP_STUDENT_LAYERS, help="student layers")
p.add_argument("--tokens", type=int, default=C.N_MAP_TOKENS)
p.add_argument("--heldout-tokens", type=int, default=200_000)
p.add_argument("--chunk-len", type=int, default=512)
p.add_argument("--skip-first", type=int, default=1,
               help="drop the first positions of every chunk (the first token has an outlier norm)")
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--ridge-lambda", type=float, default=1e-2,
               help="ridge strength, relative to mean diag(H_T^T H_T)")
p.add_argument("--corpus", default="Salesforce/wikitext")
p.add_argument("--corpus-config", default="wikitext-103-raw-v1")
p.add_argument("--corpus-split", default="train")
args = p.parse_args()

tok = M.load_tokenizer(args.teacher)
per_chunk = args.chunk_len - args.skip_first
n_fit = math.ceil(args.tokens / per_chunk)
n_held = math.ceil(args.heldout_tokens / per_chunk)
chunks = D.load_plain_chunks(tok, n_fit + n_held, args.chunk_len, args.corpus, args.corpus_config,
                             args.corpus_split)
fit_chunks, held_chunks = chunks[:n_fit], chunks[n_fit:]         # disjoint stretches of the corpus
print(f"plain text: {n_fit * per_chunk:,} tokens to fit, {n_held * per_chunk:,} held out")

teacher = M.load_model(args.teacher)
students = {tag: M.load_model(tag) for tag in args.students}
for tag in args.students:                       # activations are paired by position: tokenizers must agree
    probe = "The quick brown fox (A) jumps over 12 lazy dogs.\n"
    assert M.load_tokenizer(tag)(probe).input_ids == tok(probe).input_ids, f"tokenizer mismatch: {tag}"
pairs = {tag: [(sl, C.paired_teacher_layer(sl, M.n_layers(m), M.n_layers(teacher))) for sl in args.layers]
         for tag, m in students.items()}

maps = fit_maps(teacher, students, fit_chunks, held_chunks, pairs, args.ridge_lambda,
                args.batch_size, args.skip_first, args.seed)

for tag, by_layer in maps.items():
    summary = {}
    for sl, m in by_layer.items():
        m.update({"teacher": C.model_path(args.teacher), "student": C.model_path(tag),
                  "corpus": f"{args.corpus}/{args.corpus_config}/{args.corpus_split}"})
        f = C.map_file(args.out, tag, sl)
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(m, f)
        summary[sl] = {k: v for k, v in m.items() if not isinstance(v, torch.Tensor)}
        if C.vector_file(args.out, tag).exists() and C.vector_file(args.out, args.teacher).exists():
            _, info = directions_for(args.out, tag, sl, args.teacher)
            summary[sl]["cos_transferred_native"] = info["cos_transferred_native"]
            summary[sl]["cos_shuffled_native"] = info["cos_shuffled_native"]
    (C.map_file(args.out, tag, 0).parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{tag}] maps saved to {C.map_file(args.out, tag, 0).parent}")
