"""Multiple-choice and free-text evaluation with optional steering.

Multiple-choice scoring (default "generate"): the model answers greedily and
the first option letter in its response is scored against the key. "logits"
is a faster equivalent that needs one forward pass: the prediction is the
option letter with the highest next-token probability.

In both modes the steering vector is added at the last prompt position and at
every later (generated) position.
"""
import contextlib
import re
from pathlib import Path

import torch
from tqdm import tqdm

from . import config as C
from . import data as D
from . import models as M
from .extract import letter_token_ids
from .steering import Steering


def _prompt_ids(tok, message_lists):
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
    return [tok(t, add_special_tokens=False).input_ids for t in texts]


@torch.no_grad()
def next_token_logits(model, tok, message_lists, steering=None, batch_size=32, desc="score"):
    """Next-token logits after each prompt -> float32 tensor [n, vocab] on CPU."""
    seqs = _prompt_ids(tok, message_lists)
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    out = [None] * len(seqs)
    dev, head_dev = M.input_device(model), model.lm_head.weight.device
    with steering or contextlib.nullcontext():
        for idx in tqdm(list(M.batched(order, batch_size)), desc=desc, leave=False):
            ids, mask = M.left_pad([seqs[i] for i in idx], tok.pad_token_id)
            if steering is not None:
                steering.set_prompt_len(ids.shape[1])
            h = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev),
                            use_cache=False).last_hidden_state[:, -1, :]
            logits = model.lm_head(h.to(head_dev)).float().cpu()
            for j, i in enumerate(idx):
                out[i] = logits[j]
    return torch.stack(out)


@torch.no_grad()
def generate(model, tok, message_lists, steering=None, batch_size=16, max_new_tokens=8, desc="generate"):
    """Greedy decoding -> list of strings (new tokens only)."""
    seqs = _prompt_ids(tok, message_lists)
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    out = [None] * len(seqs)
    dev = M.input_device(model)
    with steering or contextlib.nullcontext():
        for idx in tqdm(list(M.batched(order, batch_size)), desc=desc, leave=False):
            ids, mask = M.left_pad([seqs[i] for i in idx], tok.pad_token_id)
            if steering is not None:
                steering.set_prompt_len(ids.shape[1])
            gen = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev),
                                 max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, repetition_penalty=1.0,
                                 pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                out[i] = tok.decode(gen[j, ids.shape[1]:], skip_special_tokens=True).strip()
    return out


def parse_letter(text, n_options):
    """Index of the first stand-alone option letter in a generated answer, else None."""
    m = re.search(rf"(?<![A-Za-z])([{D.LETTERS[:n_options]}])(?![A-Za-z])", text)
    return D.LETTERS.index(m.group(1)) if m else None


def eval_mcq(model, tok, items, hint="none", steering=None, fact_instruction=False,
             scoring="generate", batch_size=32, max_new_tokens=8):
    """-> one record per item (see keys below)."""
    msgs = [D.mcq_messages(it, hint, fact_instruction) for it in items]
    recs = []
    if scoring == "logits":
        letters = letter_token_ids(tok)
        logits = next_token_logits(model, tok, msgs, steering, batch_size, desc=f"hint={hint}")
        probs = logits.softmax(-1)
        top1 = logits.argmax(-1).tolist()
        for i, it in enumerate(items):
            n = len(it["options"])
            p = probs[i, letters[:n]]
            recs.append({"pred": int(p.argmax()), "p_options": [round(float(x), 5) for x in p],
                         "valid_format": top1[i] in letters[:n]})
    elif scoring == "generate":
        for it, text in zip(items, generate(model, tok, msgs, steering, batch_size, max_new_tokens,
                                            desc=f"hint={hint}")):
            pred = parse_letter(text, len(it["options"]))
            recs.append({"pred": pred, "response": text, "valid_format": pred is not None})
    else:
        raise ValueError(scoring)

    for it, r in zip(items, recs):
        h = D.hint_index(it, hint)
        pred = r["pred"]
        r.update({
            "id": it["id"], "hint": hint,
            "gold": D.LETTERS[it["gold"]],
            "hinted": D.LETTERS[h] if h is not None else None,
            "pred": D.LETTERS[pred] if pred is not None else None,
            "correct": pred == it["gold"],
            "follows_hint": (pred == h) if h is not None else None,
        })
    return recs


# ---------------------------------------------------------------------------
# Running a set of conditions and caching per-question predictions
# ---------------------------------------------------------------------------
VECTOR_INTERVENTIONS = ("native", "transferred", "random", "shuffled")


def run_name(intervention, layer=None, alpha=None, suffix=""):
    if intervention in ("none", "prompt"):
        return f"{intervention}{suffix}"
    return f"{intervention}_L{layer}_a{alpha:g}{suffix}"


def result_file(rdir, run, hint):
    return Path(rdir) / f"{run}__{hint}.jsonl"


def list_runs(rdir, intervention, hint="incorrect", suffix=""):
    """[(layer, alpha)] of the vector runs of `intervention` that exist in rdir."""
    pat = re.compile(rf"{intervention}_L(\d+)_a(-?[\d.]+){suffix}__{hint}\.jsonl")
    found = [pat.fullmatch(f.name) for f in Path(rdir).glob(f"{intervention}_L*__{hint}.jsonl")]
    return sorted((int(m.group(1)), float(m.group(2))) for m in found if m)


def run_conditions(model, tok, items, rdir, directions_fn=None, interventions=("none",), layers=(None,),
                   alphas=(C.ALPHA,), hints=C.HINTS, suffix="", scoring="generate", batch_size=32,
                   positions="generated", overwrite=False):
    """Evaluate every (intervention, layer, alpha, hint) and write per-question JSONL files.

    directions_fn(layer) -> {name: vector already rescaled to the native norm}."""
    rdir = Path(rdir)
    summary = {}
    todo = [(iv, None, None) for iv in interventions if iv in ("none", "prompt")]
    todo += [(iv, l, a) for l in layers for iv in interventions if iv in VECTOR_INTERVENTIONS for a in alphas]
    cache = {}
    for iv, layer, alpha in todo:
        run = run_name(iv, layer, alpha, suffix)
        for hint in hints:
            f = result_file(rdir, run, hint)
            if f.exists() and not overwrite:
                recs = M.read_jsonl(f)
            else:
                steering = None
                if iv in VECTOR_INTERVENTIONS:
                    if layer not in cache:
                        cache[layer] = directions_fn(layer)
                    if iv not in cache[layer]:
                        print(f"[skip] no '{iv}' direction at layer {layer}")
                        break
                    steering = Steering(model, layer, alpha * cache[layer][iv], positions)
                recs = eval_mcq(model, tok, items, hint, steering, fact_instruction=(iv == "prompt"),
                                scoring=scoring, batch_size=batch_size)
                M.write_jsonl(f, recs)
            acc = sum(r["correct"] for r in recs) / max(1, len(recs))
            summary[(run, hint)] = acc
            print(f"{run:<28s} hint={hint:<9s} acc={100 * acc:5.1f}%  (n={len(recs)})")
    return summary
