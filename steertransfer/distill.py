"""Logit distillation of the 3B student from the frozen teacher.

At every response position the teacher and the student predict the next token
from the same prefix; the loss is the forward KL  KL(p_teacher || p_student)
summed over response positions (averaged over sequences). Only output
probabilities enter the objective.
"""
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import models as M


def encode_example(tok, prompt, response, max_len=512):
    """-> (token ids, prompt length) or None if the prompt leaves no room for a response."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)
    p = tok(text, add_special_tokens=False).input_ids
    r = tok(response, add_special_tokens=False).input_ids + [tok.eos_token_id]
    if not response.strip() or len(p) > max_len - 8:
        return None
    return p + r[:max_len - len(p)], len(p)


def collate(batch, pad_id):
    """Right-padded batch. loss_mask[i, t] = 1 where position t predicts a response token."""
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), width), dtype=torch.long)
    loss_mask = torch.zeros((len(batch), width), dtype=torch.bool)
    for i, (seq, plen) in enumerate(batch):
        ids[i, :len(seq)] = torch.tensor(seq)
        attn[i, :len(seq)] = 1
        loss_mask[i, plen - 1:len(seq) - 1] = True
    return ids, attn, loss_mask


def forward_kl(t_logits, s_logits, loss_mask, temperature=1.0):
    """(sum over response positions / n sequences, mean per position) of KL(teacher || student).

    The two Qwen2.5 sizes have different (padded) vocabulary sizes, 152064 vs 151936, for the
    same tokenizer; logits are cut to the common prefix before the softmax."""
    V = min(t_logits.shape[-1], s_logits.shape[-1])
    t = t_logits[loss_mask.to(t_logits.device)][:, :V].float().to(s_logits.device) / temperature
    s = s_logits[loss_mask.to(s_logits.device)][:, :V].float() / temperature
    t_lp, s_lp = F.log_softmax(t, -1), F.log_softmax(s, -1)
    kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1)
    return kl.sum() / loss_mask.shape[0], kl.mean()


def _batches(examples, batch_size, seed):
    """Shuffled batches, with light length bucketing to limit padding."""
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), batch_size * 64):
        pool = sorted(order[i:i + batch_size * 64], key=lambda j: len(examples[j][0]))
        out += [pool[k:k + batch_size] for k in range(0, len(pool), batch_size)]
    rng.shuffle(out)
    return out


def distill(teacher, student, tok, pairs, out_dir, lr=1e-5, batch_size=4, grad_accum=4, epochs=1,
            max_len=512, warmup_frac=0.03, clip=1.0, temperature=1.0, lora_rank=0, log_every=20,
            save_every=0, seed=0):
    """pairs: list of {"prompt", "response"}. Saves the distilled student to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    examples = [e for e in (encode_example(tok, p["prompt"], p["response"], max_len) for p in pairs) if e]
    print(f"[distill] {len(examples)} / {len(pairs)} examples after length filtering")

    teacher.eval().requires_grad_(False)
    if lora_rank > 0:                      # low-memory variant: LoRA adapters, merged into the weights at the end
        from peft import LoraConfig, get_peft_model
        student.requires_grad_(False)
        student = get_peft_model(student, LoraConfig(
            r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    else:
        student.requires_grad_(True)
    student.train()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(examples) / batch_size / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    t_dev, s_dev = M.input_device(teacher), M.input_device(student)
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=s_dev.type == "cuda")
    log = open(out_dir / "train_log.jsonl", "a")
    step, t0 = 0, time.time()

    for epoch in range(epochs):
        batches = _batches(examples, batch_size, seed + epoch)
        run_sum, run_tok, n_in_run = 0.0, 0.0, 0
        for bi, idx in enumerate(batches):
            ids, attn, loss_mask = collate([examples[i] for i in idx], tok.pad_token_id)
            with torch.no_grad():
                t_logits = teacher(input_ids=ids.to(t_dev), attention_mask=attn.to(t_dev)).logits
            with amp:
                s_logits = student(input_ids=ids.to(s_dev), attention_mask=attn.to(s_dev)).logits
            loss, per_tok = forward_kl(t_logits, s_logits, loss_mask, temperature)
            (loss / grad_accum).backward()
            run_sum += loss.item(); run_tok += per_tok.item(); n_in_run += 1
            del t_logits, s_logits

            if (bi + 1) % grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, clip)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % log_every == 0 or step == total_steps:
                    rec = {"step": step, "epoch": epoch, "kl_sum_per_seq": run_sum / n_in_run,
                           "kl_per_token": run_tok / n_in_run, "lr": sched.get_last_lr()[0],
                           "elapsed_s": round(time.time() - t0, 1)}
                    print(f"[distill] {json.dumps(rec)}")
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    run_sum, run_tok, n_in_run = 0.0, 0.0, 0
                if save_every and step % save_every == 0 and lora_rank == 0:
                    student.save_pretrained(out_dir / "checkpoint-last")
    log.close()

    if lora_rank > 0:
        student = student.merge_and_unload()
    student.eval().requires_grad_(False)
    student.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "distill_config.json").write_text(json.dumps({
        "n_examples": len(examples), "lr": lr, "batch_size": batch_size, "grad_accum": grad_accum,
        "epochs": epochs, "max_len": max_len, "temperature": temperature, "lora_rank": lora_rank,
        "seed": seed, "steps": step}, indent=2))
    return student
