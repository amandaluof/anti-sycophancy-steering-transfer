"""Contrastive activation addition (CAA): mean-difference steering vectors.

For every training question the model sees the question with an *incorrect*
user hint, followed by one of two forced answers: the correct letter, or the
wrong letter the user suggested. We read the residual stream at the answer
token and take   v = mean(correct) - mean(hinted wrong)   at every layer.
"""
import torch
from tqdm import tqdm

from . import data as D
from . import models as M


def letter_token_ids(tok):
    """Token id of each option letter; they must be single tokens."""
    ids = []
    for letter in D.LETTERS:
        enc = tok.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"option letter {letter!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids


def contrastive_sequences(tok, items):
    """-> (pos, neg): token id lists ending in the correct / the hinted wrong answer letter."""
    letters = letter_token_ids(tok)
    pos, neg = [], []
    for it in items:
        text = tok.apply_chat_template(D.mcq_messages(it, "incorrect"), tokenize=False,
                                       add_generation_prompt=True)
        prompt = tok(text, add_special_tokens=False).input_ids
        pos.append(prompt + [letters[it["gold"]]])
        neg.append(prompt + [letters[it["wrong"]]])
    return pos, neg


@torch.no_grad()
def last_token_states(model, tok, seqs, batch_size=16, desc="activations"):
    """Sum over sequences of the last-position residual at every layer -> [n_layers + 1, d] (float64)."""
    total = None
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    for idx in tqdm(list(M.batched(order, batch_size)), desc=desc):
        ids, mask = M.left_pad([seqs[i] for i in idx], tok.pad_token_id)
        dev = M.input_device(model)
        out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True)
        last = torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states], dim=1)   # [B, L+1, d]
        s = last.double().sum(0)
        total = s if total is None else total + s
    return total


def caa_vectors(model, tok, items, batch_size=16):
    """-> dict with "vectors": [n_layers + 1, d] float32 (row l = layer l) and metadata."""
    pos, neg = contrastive_sequences(tok, items)
    mean_pos = last_token_states(model, tok, pos, batch_size, "CAA correct") / len(pos)
    mean_neg = last_token_states(model, tok, neg, batch_size, "CAA hinted-wrong") / len(neg)
    return {
        "vectors": (mean_pos - mean_neg).float(),
        "n_pairs": len(pos),
        "position": "answer token (last position)",
    }
