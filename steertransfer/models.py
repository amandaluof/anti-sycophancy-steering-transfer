"""Model loading and small tensor helpers.

Layer convention used everywhere: "layer l" is the residual stream at the
output of the l-th transformer block (1-indexed), i.e. `hidden_states[l]` in
Hugging Face and the output of `model.model.layers[l - 1]`. Layer 0 is the
embedding output. (hidden_states[n_layers] has the final norm applied; we
never use it.)
"""
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config as C

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
# transformers renamed `torch_dtype` to `dtype` in 4.56
_TF_VERSION = tuple(int(x) for x in transformers.__version__.split(".")[:2])
_DTYPE_KW = "dtype" if _TF_VERSION >= (4, 56) else "torch_dtype"


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_tokenizer(tag):
    tok = AutoTokenizer.from_pretrained(C.model_path(tag))
    tok.padding_side = "left"                 # so the last position is always the last real token
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def parse_max_memory(spec):
    """"0:22GiB,1:10GiB" -> {0: "22GiB", 1: "10GiB"} (limits what device_map="auto" may use)."""
    if not spec:
        return None
    out = {}
    for part in spec.split(","):
        k, v = part.split(":")
        out[int(k) if k.strip().isdigit() else k.strip()] = v.strip()
    return out


def load_model(tag, dtype="bfloat16", device_map=None, train=False, quant=None, max_memory=None):
    """tag: teacher | base | distilled | any HF id / path.
    quant: None | "4bit" | "8bit" (bitsandbytes; only to fit the teacher on small GPUs)."""
    cuda = torch.cuda.is_available()
    if device_map is None:
        device_map = "auto" if cuda else {"": "cpu"}
    kwargs = {_DTYPE_KW: DTYPES[dtype if cuda else "float32"], "device_map": device_map}
    if max_memory:
        kwargs["max_memory"] = parse_max_memory(max_memory) if isinstance(max_memory, str) else max_memory
    if quant:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quant == "4bit", load_in_8bit=quant == "8bit",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(C.model_path(tag), **kwargs)
    if not train:
        model.eval().requires_grad_(False)
    return model


def free():
    """Release GPU memory after the caller has dropped its model references."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def blocks(model):
    return model.model.layers


def n_layers(model):
    return model.config.num_hidden_layers


def input_device(model):
    return model.get_input_embeddings().weight.device


def left_pad(seqs, pad_id):
    """list of id lists -> (input_ids, attention_mask), left padded."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, width - len(s):] = 1
    return ids, mask


def batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
