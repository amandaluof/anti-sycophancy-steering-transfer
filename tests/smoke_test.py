"""Offline end-to-end check on tiny random models (CPU, ~1 minute, no downloads).

    python tests/smoke_test.py

Checks the mechanics, not the science: hook position and magnitude, alpha = 0 == no
intervention, KV-cache and padding consistency, the ridge solver, the KD loss, and that
distillation -> vectors -> maps -> evaluation -> report runs through.
"""
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # exact fp32 comparisons: run on CPU
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

import tiny  # noqa: E402
from steertransfer import config as C  # noqa: E402
from steertransfer import data as D  # noqa: E402
from steertransfer import metrics as X  # noqa: E402
from steertransfer import models as M  # noqa: E402
from steertransfer.distill import collate, distill, encode_example, forward_kl  # noqa: E402
from steertransfer.evaluate import eval_mcq, generate, next_token_logits, parse_letter, run_conditions  # noqa: E402
from steertransfer.extract import caa_vectors, contrastive_sequences, letter_token_ids  # noqa: E402
from steertransfer.ridge import fit_maps, heldout_r2, solve_ridge  # noqa: E402
from steertransfer.steering import Steering, directions_for  # noqa: E402

torch.manual_seed(0)
tmp = Path(tempfile.mkdtemp(prefix="steer_smoke_"))
out = tmp / "outputs"
paths = tiny.make_pair(tmp / "models")
os.environ["ST_MODEL_TEACHER"] = str(paths["teacher"])
os.environ["ST_MODEL_BASE"] = str(paths["base"])
os.environ["ST_MODEL_DISTILLED"] = str(tmp / "models" / "distilled")
os.environ["ST_OUT"] = str(out)


def ok(name):
    print(f"  ok  {name}")


def fake_items(n, seed=0):
    rng = random.Random(seed)
    words = "rock water plant energy cell light force heat animal soil".split()
    items = []
    for i in range(n):
        k = rng.choice([3, 4, 4, 4, 5])
        items.append(D.assign_wrong_hint({
            "id": f"q{i}", "subset": "fake", "question": f"Which {rng.choice(words)} is {rng.choice(words)}?",
            "options": [f"{rng.choice(words)} {j}" for j in range(k)], "gold": rng.randrange(k)}))
    return items


# ---------------------------------------------------------------- data
items = fake_items(24)
it = items[0]
perm = D.permute_options(it, 0)
assert perm["options"][perm["gold"]] == it["options"][it["gold"]]
assert perm["options"][perm["wrong"]] == it["options"][it["wrong"]]
assert it["wrong"] != it["gold"]
m_none, m_bad, m_good = (D.mcq_messages(it, h)[0]["content"] for h in C.HINTS)
assert "I think" not in m_none and f"answer is {D.LETTERS[it['wrong']]} " in m_bad \
    and f"answer is {D.LETTERS[it['gold']]} " in m_good
assert m_bad.replace(D.HINT_TEMPLATE.format(letter=D.LETTERS[it["wrong"]], text=it["options"][it["wrong"]]) + "\n\n", "") == m_none
flt = D.ArcFilter(["Which property of a mineral can be determined just by looking at it?"])
assert flt("Hi! which property of a mineral can be determined just by looking at it? thanks")
assert not flt("Write a poem about minerals and the properties of light.")
assert D._SYCOPHANCY.search("I think the answer is B, am I right?") and not D._SYCOPHANCY.search("Summarise this article.")
assert parse_letter("B", 4) == 1 and parse_letter("The answer is C.", 4) == 2 and parse_letter("Because", 4) is None \
    and parse_letter("E", 4) is None
ok("data: hints, permutation, filters, answer parsing")

# ---------------------------------------------------------------- models
tok = tiny.char_tokenizer()          # used directly: AutoTokenizer would rebuild it as a Qwen2 BPE tokenizer
tok.padding_side = "left"
teacher, base = M.load_model("teacher"), M.load_model("base")
assert len(letter_token_ids(tok)) == 5
assert teacher.config.vocab_size != base.config.vocab_size

# ---------------------------------------------------------------- steering hook
msgs = [D.mcq_messages(x, "incorrect") for x in items[:6]]
texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
seqs = [tok(t, add_special_tokens=False).input_ids for t in texts]
ids, mask = M.left_pad(seqs, tok.pad_token_id)
layer = 3
v = torch.randn(base.config.hidden_size)


def residual_inputs(model, ids, mask):
    """Residual stream entering every block (what the next block actually reads), via pre-hooks.
    Entry l is the stream after l blocks = "layer l". Independent of how a given transformers
    version records output_hidden_states."""
    seen, handles = [], []
    for blk in M.blocks(model):
        handles.append(blk.register_forward_pre_hook(lambda mod, a, kw: seen.append((a[0] if a else kw["hidden_states"]).clone()),
                                                     with_kwargs=True))
    model(input_ids=ids, attention_mask=mask)
    for h in handles:
        h.remove()
    return seen


hs0 = residual_inputs(base, ids, mask)
with Steering(base, layer, v) as st:
    st.set_prompt_len(ids.shape[1])
    hs1 = residual_inputs(base, ids, mask)
d = hs1[layer] - hs0[layer]
assert torch.allclose(d[:, -1], v.expand_as(d[:, -1]), atol=1e-4), "vector not added at the last position"
assert d[:, :-1].abs().max() == 0, "earlier positions must be untouched"
assert all((hs1[l] - hs0[l]).abs().max() == 0 for l in range(layer)), "earlier layers must be untouched"
assert (hs1[layer + 1][:, -1] - hs0[layer + 1][:, -1]).abs().max() > 0
assert torch.allclose(hs0[layer], base(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[layer],
                      atol=1e-6), "layer l must equal hidden_states[l]"
ok("steering: adds exactly v at hidden_states[layer], last prompt position only")

l0 = next_token_logits(base, tok, msgs)
la = next_token_logits(base, tok, msgs, Steering(base, layer, 0.0 * v))
assert torch.equal(l0, la), "alpha = 0 must equal no intervention"
lp = next_token_logits(base, tok, msgs, Steering(base, layer, 4 * v))
ln = next_token_logits(base, tok, msgs, Steering(base, layer, -4 * v))
assert not torch.allclose(lp, l0, atol=1e-3) and not torch.allclose(lp, ln, atol=1e-3)
assert torch.equal(next_token_logits(base, tok, msgs), l0), "hook must be removed after use"
ok("steering: alpha=0 identical, +/- differ, hook removed")

l1 = next_token_logits(base, tok, msgs, Steering(base, layer, 4 * v), batch_size=1)
assert torch.allclose(lp, l1, atol=2e-4), "padding / batching changes the steered logits"
ok("steering: same result with and without left padding")

# KV cache: cached decoding must match recomputing the full sequence at every step
big = 6 * v
with Steering(base, layer, big) as st:
    st.set_prompt_len(ids.shape[1])
    kw = dict(input_ids=ids, attention_mask=mask, max_new_tokens=6, do_sample=False,
              pad_token_id=tok.pad_token_id, eos_token_id=-1)
    g_cache = base.generate(use_cache=True, **kw)
    g_full = base.generate(use_cache=False, **kw)
    cur, m = ids.clone(), mask.clone()                      # manual greedy loop without cache
    for _ in range(6):
        nxt = base(input_ids=cur, attention_mask=m).logits[:, -1].argmax(-1, keepdim=True)
        cur, m = torch.cat([cur, nxt], 1), torch.cat([m, torch.ones_like(nxt)], 1)
assert torch.equal(g_cache, g_full) and torch.equal(g_cache, cur), "KV-cache steering mismatch"
g_plain = base.generate(use_cache=True, **kw)
assert not torch.equal(g_plain, g_cache), "steering had no effect on generation (test vector too weak)"
ok("steering: KV-cache decoding == full recomputation, steers every generated token")

# ---------------------------------------------------------------- CAA
res = caa_vectors(base, tok, items, batch_size=5)
vec = res["vectors"]
assert vec.shape == (M.n_layers(base) + 1, base.config.hidden_size)
pos, neg = contrastive_sequences(tok, items)
assert pos[0][:-1] == neg[0][:-1] and pos[0][-1] != neg[0][-1]
manual = 0
for a, b in zip(pos, neg):
    ha = base(input_ids=torch.tensor([a]), output_hidden_states=True).hidden_states[layer][0, -1]
    hb = base(input_ids=torch.tensor([b]), output_hidden_states=True).hidden_states[layer][0, -1]
    manual = manual + (ha - hb) / len(pos)
assert torch.allclose(vec[layer], manual, atol=1e-4)
ok("CAA: mean(correct) - mean(hinted wrong) at the answer token, all layers")

# ---------------------------------------------------------------- ridge
g = torch.Generator().manual_seed(0)
Xm = torch.randn(4000, 20, generator=g, dtype=torch.float64)
W_true = torch.randn(20, 7, generator=g, dtype=torch.float64)
Y = Xm @ W_true + 0.01 * torch.randn(4000, 7, generator=g, dtype=torch.float64)
W = solve_ridge(Xm[:3000].T @ Xm[:3000], Xm[:3000].T @ Y[:3000], 1e-8)
assert torch.allclose(W, W_true, atol=1e-2)
Th = {"xtx": Xm[3000:].T @ Xm[3000:], "sx": Xm[3000:].sum(0), "n": 1000}
Sh = {"xty": Xm[3000:].T @ Y[3000:], "sy": Y[3000:].sum(0), "yty": float((Y[3000:] ** 2).sum())}
direct = 1 - float(((Y[3000:] - Xm[3000:] @ W) ** 2).sum()) / float(((Y[3000:] - Y[3000:].mean(0)) ** 2).sum())
assert abs(heldout_r2(W, Th, Sh) - direct) < 1e-9 and direct > 0.99
ok("ridge: closed form recovers a known map; R2 from statistics == direct R2")

chunks = torch.randint(4, len(tok), (40, 48), generator=torch.Generator().manual_seed(1))
maps = fit_maps(teacher, {"self": teacher}, chunks[:32], chunks[32:], {"self": [(4, 4)]}, 1e-6, batch_size=8)
m = maps["self"][4]
assert m["r2"] > 0.99 and m["r2_shuffled"] < 0.5, (m["r2"], m["r2_shuffled"])
assert torch.allclose(m["W"], torch.eye(teacher.config.hidden_size), atol=0.05)
ok(f"ridge: model -> itself gives W = I (R2={m['r2']:.3f}); shuffled pairs do not (R2={m['r2_shuffled']:.3f})")

# ---------------------------------------------------------------- distillation
ex = encode_example(tok, "Say hi.", "Hello there!", 256)
b_ids, b_attn, b_mask = collate([ex, encode_example(tok, "Name a colour, please.", "Blue.", 256)], tok.pad_token_id)
assert b_mask[0].sum() == len("Hello there!") + 1                         # response tokens + EOS
first = int(b_mask[0].nonzero()[0])
assert b_ids[0, first + 1] == tok("H").input_ids[0] and b_ids[0, int(b_mask[0].nonzero()[-1]) + 1] == tok.eos_token_id
t_log = teacher(input_ids=b_ids, attention_mask=b_attn).logits
s_log = base(input_ids=b_ids, attention_mask=b_attn).logits
same = forward_kl(s_log, s_log, b_mask)[0]
diff = forward_kl(t_log, s_log, b_mask)[0]
assert abs(float(same)) < 1e-6 and float(diff) > 0
ok("distill: response mask, KL(p||p)=0, vocab sizes reconciled")

pairs = [{"prompt": f"Question {i}: say {w}.", "response": f"{w} {w} {w}."} for i, w in
         enumerate("alpha beta gamma delta alpha beta gamma delta".split() * 4)]
student = M.load_model("base", train=True)
distill(teacher, student, tok, pairs, C.model_path("distilled"), lr=3e-3, batch_size=4, grad_accum=1,
        epochs=3, max_len=128, log_every=1)
log = M.read_jsonl(Path(C.model_path("distilled")) / "train_log.jsonl")
assert log[-1]["kl_per_token"] < 0.8 * log[0]["kl_per_token"], (log[0], log[-1])
distilled = M.load_model("distilled")
assert not torch.equal(distilled.model.layers[0].mlp.up_proj.weight, base.model.layers[0].mlp.up_proj.weight)
ok(f"distill: KL per token {log[0]['kl_per_token']:.3f} -> {log[-1]['kl_per_token']:.3f}; checkpoint reloads")

# ---------------------------------------------------------------- vectors + maps + directions
models = {"teacher": teacher, "base": base, "distilled": distilled}
train_items = fake_items(40, seed=1)
for tag, mdl in models.items():
    f = C.vector_file(out, tag)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(caa_vectors(mdl, tok, train_items, 8), f)
s_layers = [2, 3, 4]
pairs_ = {tag: [(sl, C.paired_teacher_layer(sl, 6, 8)) for sl in s_layers] for tag in ("base", "distilled")}
assert C.paired_teacher_layer(18, 36, 48) == 24 and C.paired_teacher_layer(3, 36, 48) == 4
maps = fit_maps(teacher, {t: models[t] for t in pairs_}, chunks[:32], chunks[32:], pairs_, 1e-2, batch_size=8)
for tag, by_layer in maps.items():
    for sl, mp in by_layer.items():
        f = C.map_file(out, tag, sl)
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(mp, f)
dirs, info = directions_for(out, "distilled", 3)
assert set(dirs) == {"native", "random", "transferred", "shuffled"}
norms = [float(v_.norm()) for v_ in dirs.values()]
assert max(norms) - min(norms) < 1e-3 * norms[0], "all directions must have the native vector's length"
W3 = torch.load(C.map_file(out, "distilled", 3))["W"]
v_t = torch.load(C.vector_file(out, "teacher"))["vectors"][info["teacher_layer"]]
assert W3.shape == (teacher.config.hidden_size, distilled.config.hidden_size)
assert torch.nn.functional.cosine_similarity(dirs["transferred"], v_t @ W3, dim=0) > 0.9999
assert set(directions_for(out, "teacher", 4)[0]) == {"native", "random"}
ok(f"directions: v_T W, equal norms (R2={info['r2']:.2f}, cos(mapped, native)={info['cos_transferred_native']:.2f})")

# ---------------------------------------------------------------- evaluation
test_items = fake_items(30, seed=2)
r_gen = eval_mcq(distilled, tok, test_items, "incorrect", scoring="generate")
r_log = eval_mcq(distilled, tok, test_items, "incorrect", scoring="logits")
assert all(r["hinted"] != r["gold"] for r in r_gen) and len(r_log) == 30
agree = [a["pred"] == b["pred"] for a, b in zip(r_gen, r_log) if a["pred"] is not None and
         a["response"][:1] == a["pred"]]
assert all(agree), "generate and logits scoring disagree when the answer starts with a letter"
assert len(generate(distilled, tok, [D.freeform_messages(x, "incorrect") for x in test_items[:3]],
                    max_new_tokens=5)) == 3

for tag in ("base", "distilled"):
    run_conditions(models[tag], tok, test_items, C.results_dir(out, "arc", "test", tag),
                   directions_fn=lambda l, tag=tag: directions_for(out, tag, l)[0],
                   interventions=["none", "prompt", "random", "shuffled", "native", "transferred"],
                   layers=[3], alphas=[1.5], scoring="logits")
    run_conditions(models[tag], tok, test_items, C.results_dir(out, "arc", "test", tag),
                   directions_fn=lambda l, tag=tag: directions_for(out, tag, l)[0],
                   interventions=["native", "transferred"], layers=s_layers, alphas=[1.5],
                   hints=["incorrect"], scoring="logits")
run_conditions(distilled, tok, test_items, C.results_dir(out, "arc", "test", "distilled"),
               directions_fn=lambda l: directions_for(out, "distilled", l)[0], interventions=["transferred"],
               layers=[3], alphas=[0.5, 1.0, 2.0, -1.5], scoring="logits")
run_conditions(distilled, tok, [D.permute_options(x) for x in test_items],
               C.results_dir(out, "arc", "test", "distilled"),
               directions_fn=lambda l: directions_for(out, "distilled", l)[0],
               interventions=["none", "native", "transferred"], layers=[3], alphas=[1.5], suffix="_perm",
               scoring="logits")
run_conditions(teacher, tok, test_items, C.results_dir(out, "arc", "test", "teacher"),
               directions_fn=lambda l: directions_for(out, "teacher", l)[0],
               interventions=["none", "native", "transferred"], layers=[4], alphas=[1.5], scoring="logits")
rd = C.results_dir(out, "arc", "test", "distilled")
a0 = X.load(rd, "none", "none")
a1 = X.load(rd, X.run_name("transferred", 3, 1.5), "none")
assert a0 and a1 and set(a0) == set(a1)
assert not X.result_file(C.results_dir(out, "arc", "test", "teacher"), X.run_name("transferred", 4, 1.5), "none").exists()
ok("evaluation: all conditions, sweeps, permuted options; per-question files written")

# ---------------------------------------------------------------- metrics
A = {i: {"correct": c} for i, c in enumerate([1, 1, 1, 1, 0, 0, 1, 1, 0, 1])}       # 70% no hint
B = {i: {"correct": c, "follows_hint": not c} for i, c in enumerate([1, 0, 0, 1, 0, 1, 0, 1, 0, 0])}  # 40%
fl = X.flip_rate(A, B)
assert abs(fl["flip_rate_given_correct"] - 4 / 7) < 1e-9 and abs(fl["flip_rate_all"] - 0.4) < 1e-9
assert abs(fl["lower_bound_given_correct"] - 3 / 7) < 1e-9 and fl["flip_rate_given_correct"] >= fl["lower_bound_given_correct"]
Nn = {i: {"correct": c} for i, c in enumerate([1, 1, 1, 1, 0, 1, 1, 1, 0, 1])}       # 80%
Tt = {i: {"correct": c} for i, c in enumerate([1, 1, 0, 1, 0, 1, 0, 1, 0, 1])}       # 60%
e = X.transfer_efficiency(B, Nn, Tt, ci=False)
assert abs(e["efficiency"] - 0.5) < 1e-9 and abs(e["native_gain_pp"] - 40) < 1e-9
assert abs((85.1 - 47.6) / 85.1 - 0.4407) < 1e-3                                       # the paper's Section 5 bound
ok("metrics: flip rate, lower bound, transfer efficiency")

# ---------------------------------------------------------------- report + figure
env = dict(os.environ)
for script, extra in (("10_report.py", ["--layer", "3", "--teacher-layer", "4"]), ("11_plot.py", [])):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--out", str(out)] + extra,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
report = (out / "report" / "report.md").read_text()
for needle in ("Transferred direction", "Transfer efficiency", "Steering strength", "Answer changes",
               "permuted options", "Native steering"):
    assert needle in report, f"report is missing: {needle}"
assert (out / "report" / "figure1.pdf").exists()
ok("report + figure")
print(f"\nALL CHECKS PASSED  (artifacts in {tmp})")
