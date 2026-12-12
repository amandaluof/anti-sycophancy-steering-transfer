"""Ridge map from teacher to student activations, fitted on plain text.

    W = argmin_M  ||H_S - H_T M||_F^2 + lambda ||M||_F^2 ,      v_{T->S} = v_T W

Both models read the same token ids (shared tokenizer), so activations are
paired position by position. We never store activations: one pass accumulates
the sufficient statistics H_T^T H_T and H_T^T H_S (float64), from which the
closed-form solution and the held-out R^2 are computed.

The shuffled-pair control uses the same activations but pairs every teacher
state with the student state of a *different* token (random permutation of
the student rows inside each batch of chunks).
"""
import torch
from tqdm import tqdm

from . import models as M


@torch.no_grad()
def _layer_states(model, ids, layers, skip_first):
    """{layer: [B * (T - skip_first), d]} for the requested layers (on the layer's own device)."""
    dev = M.input_device(model)
    out = model(input_ids=ids.to(dev), attention_mask=torch.ones_like(ids).to(dev),
                output_hidden_states=True)
    return {l: out.hidden_states[l][:, skip_first:, :].reshape(-1, out.hidden_states[l].shape[-1])
            for l in layers}


@torch.no_grad()
def collect_stats(teacher, students, chunks, pairs, batch_size=8, skip_first=1, seed=0,
                  work_device=None, desc="map stats"):
    """One pass over `chunks` ([n, T] token ids).

    students: {name: model};  pairs: {name: [(student_layer, teacher_layer), ...]}
    Returns (T, S):
      T[tl]        = {xtx [dT, dT], sx [dT], n}
      S[name][sl]  = {xty [dT, dS], xty_shuf [dT, dS], sy [dS], yty (float)}
    """
    work_device = work_device or M.default_device()
    t_layers = sorted({tl for ps in pairs.values() for _, tl in ps})
    gen = torch.Generator().manual_seed(seed)
    T = {}
    S = {name: {} for name in students}

    for b in tqdm(range(0, len(chunks), batch_size), desc=desc):
        ids = chunks[b:b + batch_size]
        X = {l: h.to(work_device, torch.float32) for l, h in
             _layer_states(teacher, ids, t_layers, skip_first).items()}
        n = next(iter(X.values())).shape[0]
        perm = torch.randperm(n, generator=gen).to(work_device)
        for tl, x in X.items():
            st = T.setdefault(tl, {"xtx": 0, "sx": 0, "n": 0})
            st["xtx"] = st["xtx"] + (x.T @ x).double().cpu()
            st["sx"] = st["sx"] + x.double().sum(0).cpu()
            st["n"] += n
        for name, model in students.items():
            s_layers = [sl for sl, _ in pairs[name]]
            Y = _layer_states(model, ids, s_layers, skip_first)
            for sl, tl in pairs[name]:
                y = Y[sl].to(work_device, torch.float32)
                st = S[name].setdefault(sl, {"xty": 0, "xty_shuf": 0, "sy": 0, "yty": 0.0})
                st["xty"] = st["xty"] + (X[tl].T @ y).double().cpu()
                st["xty_shuf"] = st["xty_shuf"] + (X[tl].T @ y[perm]).double().cpu()
                st["sy"] = st["sy"] + y.double().sum(0).cpu()
                st["yty"] += float((y.double() ** 2).sum())
            del Y
        del X
    return T, S


def solve_ridge(xtx, xty, lam_rel, device="cpu"):
    """W = (H_T^T H_T + lam I)^-1 H_T^T H_S, with lam = lam_rel * mean(diag(H_T^T H_T)) so that
    lam_rel does not depend on the activation scale. No intercept (it would cancel in v_T W)."""
    xtx, xty = xtx.to(device), xty.to(device)
    lam = lam_rel * xtx.diagonal().mean()
    A = xtx + lam * torch.eye(xtx.shape[0], dtype=xtx.dtype, device=device)
    try:
        W = torch.cholesky_solve(xty, torch.linalg.cholesky(A))
    except RuntimeError:                       # not numerically PD: fall back to LU
        W = torch.linalg.solve(A, xty)
    return W.cpu()


def heldout_r2(W, Th, Sh):
    """R^2 = 1 - ||H_S - H_T W||^2 / ||H_S - mean(H_S)||^2 on held-out text
    (pooled over student dimensions), computed from the held-out statistics."""
    W = W.double()
    sse = Sh["yty"] - 2 * float((W * Sh["xty"]).sum()) + float(((Th["xtx"] @ W) * W).sum())
    sst = Sh["yty"] - float(Sh["sy"] @ Sh["sy"]) / Th["n"]
    return 1.0 - sse / sst


def fit_maps(teacher, students, fit_chunks, held_chunks, pairs, lam_rel=1e-2, batch_size=8,
             skip_first=1, seed=0, work_device=None):
    """Fit one map (and its shuffled-pair control) per student and layer pair.
    Returns {name: {student_layer: map dict}}."""
    work_device = work_device or M.default_device()
    Tf, Sf = collect_stats(teacher, students, fit_chunks, pairs, batch_size, skip_first, seed,
                           work_device, "fit stats")
    Th, Sh = collect_stats(teacher, students, held_chunks, pairs, batch_size, skip_first, seed + 1,
                           work_device, "held-out stats")
    maps = {name: {} for name in students}
    for name in students:
        for sl, tl in pairs[name]:
            W = solve_ridge(Tf[tl]["xtx"], Sf[name][sl]["xty"], lam_rel, work_device)
            W_shuf = solve_ridge(Tf[tl]["xtx"], Sf[name][sl]["xty_shuf"], lam_rel, work_device)
            r2 = heldout_r2(W, Th[tl], Sh[name][sl])
            r2_shuf = heldout_r2(W_shuf, Th[tl], Sh[name][sl])
            maps[name][sl] = {
                "W": W.float(), "W_shuffled": W_shuf.float(),
                "student_layer": sl, "teacher_layer": tl, "lambda_rel": lam_rel,
                "r2": r2, "r2_shuffled": r2_shuf,
                "n_fit_tokens": Tf[tl]["n"], "n_heldout_tokens": Th[tl]["n"],
            }
            print(f"[map] {name} S{sl} <- T{tl}: R2={r2:.4f}  shuffled-pair R2={r2_shuf:.4f}")
    return maps
