"""Tiny random Qwen2-architecture models for testing the pipeline without downloads or GPUs."""
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

CHATML = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] "
    "+ '<|im_end|>' + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def char_tokenizer():
    """Character-level tokenizer with a ChatML template (option letters are single tokens)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    vocab = {"<unk>": 0, "<|endoftext|>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
    for ch in [chr(i) for i in range(32, 127)] + ["\n"]:
        vocab[ch] = len(vocab)
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    t.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>", additional_special_tokens=["<|im_start|>"])
    tok.chat_template = CHATML
    return tok


def make_model(path, tok, hidden, layers, extra_vocab=0, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok) + extra_vocab, hidden_size=hidden, intermediate_size=2 * hidden,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=2048, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
    model = Qwen2ForCausalLM(cfg)
    Path(path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path


def make_pair(root, tok=None, teacher=(96, 8), student=(64, 6)):
    """Teacher / student with the same depth ratio idea as 14B / 3B (different width and depth,
    and a teacher vocabulary padded beyond the student's, as in Qwen2.5)."""
    tok = tok or char_tokenizer()
    root = Path(root)
    return {
        "teacher": make_model(root / "teacher", tok, *teacher, extra_vocab=16, seed=1),
        "base": make_model(root / "base", tok, *student, seed=2),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer to use instead of the character-level one, e.g. Qwen/Qwen2.5-3B-Instruct")
    a = ap.parse_args()
    tk = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.tokenizer)
    print(make_pair(a.root, tk))
