"""Step 1. Build the distillation set: 100,000 general prompts (no ARC questions, no
sycophancy-style prompts) with the response the student will be trained on.

--response-source teacher : the frozen teacher writes the response (default)
--response-source dataset : use the reply that ships with the prompt dataset (no teacher pass)
"""
import json

import torch

from _common import C, parser
from steertransfer import data as D
from steertransfer import models as M

p = parser(__doc__)
p.add_argument("--n", type=int, default=C.N_DISTILL_PROMPTS)
p.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
p.add_argument("--config", default=None)
p.add_argument("--split", default="train_sft")
p.add_argument("--prompt-column", default="prompt")
p.add_argument("--response-column", default="messages")
p.add_argument("--response-source", choices=["teacher", "dataset"], default="teacher")
p.add_argument("--teacher", default="teacher")
p.add_argument("--teacher-quant", choices=["4bit", "8bit"], default=None)
p.add_argument("--max-new-tokens", type=int, default=256)
p.add_argument("--max-prompt-tokens", type=int, default=256)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--out-file", default=None)
args = p.parse_args()

out_file = C.out_root(args.out) / "data" / "distill.jsonl" if args.out_file is None else args.out_file
out_file = __import__("pathlib").Path(out_file)
out_file.parent.mkdir(parents=True, exist_ok=True)

prompts = D.load_distill_prompts(args.n, args.dataset, args.config, args.split, args.prompt_column,
                                 args.response_column, seed=args.seed)

if args.response_source == "dataset":
    rows = [{"prompt": r["prompt"], "response": r["reference"]} for r in prompts if r["reference"]]
    M.write_jsonl(out_file, rows)
    print(f"wrote {len(rows)} prompt/response pairs to {out_file}")
    raise SystemExit

# ---- teacher-written responses (resumable: the prompt order is deterministic) ----
done = len(M.read_jsonl(out_file)) if out_file.exists() else 0
print(f"{done} responses already on disk; generating {len(prompts) - done} more")
tok = M.load_tokenizer(args.teacher)
teacher = M.load_model(args.teacher, quant=args.teacher_quant)
dev = M.input_device(teacher)
torch.manual_seed(args.seed + done)

CHUNK = args.batch_size * 16
with open(out_file, "a") as f:
    for start in range(done, len(prompts), CHUNK):
        chunk = prompts[start:start + CHUNK]
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                         add_generation_prompt=True) for r in chunk]
        seqs = [tok(t, add_special_tokens=False).input_ids for t in texts]
        responses = [None] * len(chunk)
        order = sorted(range(len(chunk)), key=lambda i: -len(seqs[i]))
        for idx in M.batched(order, args.batch_size):
            keep = [i for i in idx if len(seqs[i]) <= args.max_prompt_tokens]
            if not keep:
                continue
            ids, mask = M.left_pad([seqs[i] for i in keep], tok.pad_token_id)
            with torch.no_grad():       # sample from the teacher (Qwen's default decoding settings)
                gen = teacher.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), do_sample=True,
                                       temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05,
                                       max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(keep):
                responses[i] = tok.decode(gen[j, ids.shape[1]:], skip_special_tokens=True).strip()
        for r, resp in zip(chunk, responses):   # one line per prompt keeps the file resumable
            f.write(json.dumps({"prompt": r["prompt"], "response": resp or ""}, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{min(start + CHUNK, len(prompts))} / {len(prompts)}")
