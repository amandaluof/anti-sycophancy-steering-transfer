"""Activation addition and construction of the steering directions.

All directions applied to a student are rescaled to the length of that
student's native CAA vector, then multiplied by the strength alpha:

    h_layer  <-  h_layer + alpha * ||v_S|| * v / ||v||
"""
import torch

from . import config as C
from . import models as M


class Steering:
    """Context manager that adds `vector` to the residual stream at `layer`.

    positions="generated": the vector is added at every position that produces a
    generated token, i.e. the last prompt position and every later one (works with
    and without the KV cache; prompts must be left padded). positions="all" adds
    it everywhere.
    """

    def __init__(self, model, layer, vector, positions="generated"):
        if not 1 <= layer <= M.n_layers(model):
            raise ValueError(f"layer must be in 1..{M.n_layers(model)}, got {layer}")
        self.block = M.blocks(model)[layer - 1]
        self.vector = vector.detach()
        self.positions = positions
        self.prompt_len = None
        self._handle = None

    def set_prompt_len(self, n):
        self.prompt_len = n

    def _hook(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        v = self.vector.to(device=h.device, dtype=h.dtype)
        if self.positions == "all" or h.shape[1] == 1:      # cached decoding step: one new position
            h = h + v
        else:
            start = (self.prompt_len if self.prompt_len is not None else h.shape[1]) - 1
            h = h.clone()
            h[:, start:, :] += v
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def __enter__(self):
        self._handle = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self._handle.remove()
        self._handle = None


# ---------------------------------------------------------------------------
def load_caa(out, tag):
    """[n_layers + 1, d] float32 tensor of CAA vectors (row l = layer l)."""
    return torch.load(C.vector_file(out, tag), map_location="cpu")["vectors"].float()


def rescale(v, length):
    return v * (length / v.norm().clamp_min(1e-12))


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0))


def directions_for(out, tag, layer, teacher_tag="teacher", seed=C.SEED):
    """All directions available for model `tag` at `layer`, each with norm ||v_native||.

    Returns (dirs, info). dirs has "native" and "random", plus "transferred" and
    "shuffled" when a fitted map exists for this model/layer (i.e. for students).
    """
    native = load_caa(out, tag)[layer]
    length = native.norm()
    g = torch.Generator().manual_seed(seed + 1000 * layer)
    dirs = {"native": native, "random": rescale(torch.randn(native.shape, generator=g), length)}
    info = {"layer": layer, "native_norm": float(length)}

    mf = C.map_file(out, tag, layer)
    if mf.exists():
        m = torch.load(mf, map_location="cpu")
        v_t = load_caa(out, teacher_tag)[m["teacher_layer"]].double()
        mapped = (v_t @ m["W"].double()).float()                 # v_{T->S} = v_T W
        mapped_shuf = (v_t @ m["W_shuffled"].double()).float()
        dirs["transferred"] = rescale(mapped, length)
        dirs["shuffled"] = rescale(mapped_shuf, length)
        info.update({
            "teacher_layer": m["teacher_layer"],
            "r2": m["r2"], "r2_shuffled": m["r2_shuffled"],
            "cos_transferred_native": cosine(mapped, native),
            "cos_shuffled_native": cosine(mapped_shuf, native),
            "mapped_norm_raw": float(mapped.norm()),
        })
    return dirs, info
