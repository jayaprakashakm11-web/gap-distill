"""Stage 3 - Distil the verified traces into the student.

The frozen teacher and the trainable student are co-resident on the GPU. For each batch of
verified traces, the teacher does a no-grad forward pass while the student does a forward and
backward pass. The loss combines two aligned signals on the answer tokens only:

    loss = alpha * T^2 * KL(teacher || student)   +   (1 - alpha) * CE(student, correct token)

KL (the "soft" signal) pulls the student's whole distribution toward the teacher's at each step
of a correct solution; CE (the "hard" signal) pulls it toward the exact verified token.

Run:  python -m gap_distill.train --arm targeted --target 400 [--config run_config.json]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .common import load_causal_lm, log_phase, refuse_if_serialized, set_seed
from .config import Config


def kd_loss(student_logits, teacher_logits, labels, *, alpha: float, temperature: float, chunk: int):
    """Knowledge-distillation loss over the answer tokens of one batch.

    student_logits, teacher_logits : (batch, seq, vocab) raw scores
    labels                         : (batch, seq) target token ids, with -100 on tokens to ignore

    Key details, each with a reason:
      * Vocab slice to min(...): teacher and student vocabularies differ slightly, so KL is only
        defined over the shared head.
      * Shift by one ([:, :-1] vs labels[:, 1:]): a model's output at position i predicts token
        i+1, so predictions are aligned with the next actual token.
      * Mask on labels != -100: only the answer tokens are scored; the question is ignored.
      * fp32 + chunking: the 152k-wide softmax is done in float32 for numerical safety, in chunks
        to bound transient memory.
      * T^2 factor: raising the temperature shrinks the soft term's gradient by ~1/T^2;
        multiplying by T^2 restores its balance against the CE term.
    """
    import torch
    import torch.nn.functional as F

    vocab = min(student_logits.size(-1), teacher_logits.size(-1))
    s = student_logits[:, :-1, :vocab]
    t = teacher_logits[:, :-1, :vocab]
    target = labels[:, 1:]

    mask = target != -100
    n_tokens = int(mask.sum())
    if n_tokens == 0:
        return student_logits.sum() * 0.0, 0.0, 0.0, 0

    s = s[mask]            # (n_tokens, vocab)
    t = t[mask]
    target = target[mask]

    ce = F.cross_entropy(s.float(), target)

    kl_total = s.new_zeros((), dtype=torch.float32)
    for i in range(0, n_tokens, chunk):
        s_logprob = (s[i:i + chunk].float() / temperature).log_softmax(-1)
        t_scaled = t[i:i + chunk].float() / temperature
        kl_total = kl_total + (t_scaled.softmax(-1) * (t_scaled.log_softmax(-1) - s_logprob)).sum()
    kl = kl_total / n_tokens

    loss = alpha * (temperature ** 2) * kl + (1.0 - alpha) * ce
    return loss, float(kl.detach()), float(ce.detach()), n_tokens


def build_examples(traces_path: Path, tokenizer, seq_len: int):
    """Turn each verified trace into (token_ids, labels), with the question tokens masked to -100
    so loss is computed only on the assistant's reasoning."""
    examples = []
    for line in open(traces_path):
        if not line.strip():
            continue
        rec = json.loads(line)
        convo = [{"role": "user", "content": rec["user"]},
                 {"role": "assistant", "content": rec["assistant"]}]
        prompt_ids = tokenizer.apply_chat_template(convo[:-1], add_generation_prompt=True, tokenize=True)
        full_ids = tokenizer.apply_chat_template(convo, add_generation_prompt=False, tokenize=True)
        if len(prompt_ids) >= seq_len - 8 or len(full_ids) <= len(prompt_ids):
            continue
        full_ids = full_ids[:seq_len]
        labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[:len(full_ids)]
        examples.append((full_ids, labels))
    return examples


def iter_batches(examples, micro_batch: int, pad_id: int, seq_len: int):
    import torch
    random.shuffle(examples)
    for start in range(0, len(examples), micro_batch):
        chunk = examples[start:start + micro_batch]
        width = min(seq_len, ((max(len(ids) for ids, _ in chunk) + 63) // 64) * 64)
        x = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        y = torch.full((len(chunk), width), -100, dtype=torch.long)
        for j, (ids, labels) in enumerate(chunk):
            m = min(len(ids), width)
            x[j, :m] = torch.tensor(ids[:m])
            attn[j, :m] = 1
            y[j, :m] = torch.tensor(labels[:m])
        yield x.to("cuda:0"), attn.to("cuda:0"), y.to("cuda:0")


def main() -> None:
    ap = argparse.ArgumentParser(description="Distil verified traces into the student.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", required=True, choices=["targeted", "uniform"])
    ap.add_argument("--target", type=int, default=None, help="not used in training; kept for symmetry")
    args = ap.parse_args()

    refuse_if_serialized()
    cfg = Config.load(args.config) if args.config else Config()
    set_seed(cfg.seed)

    import torch
    from transformers import AutoConfig, GenerationConfig, get_cosine_schedule_with_warmup

    import time
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    _t0 = time.time()

    teacher, tok = load_causal_lm(cfg.teacher, cfg.attn_implementation, for_generation=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student, _ = load_causal_lm(cfg.student, cfg.attn_implementation, for_generation=False)
    for p in student.parameters():
        p.requires_grad_(True)                          # full fine-tuning beats LoRA on reasoning
    if cfg.gradient_checkpointing:
        student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
        student.config.use_cache = False

    examples = build_examples(cfg.traces_path(args.arm), tok, cfg.seq_len)
    assert examples, "no usable training examples - check the traces file"
    print(f"[{args.arm}] training on {len(examples)} verified traces", flush=True)

    steps_per_epoch = max(1, len(examples) // cfg.micro_batch // cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    params = [p for p in student.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * cfg.warmup_frac), total_steps)

    student.train()
    step = 0
    for epoch in range(cfg.epochs):
        opt.zero_grad(set_to_none=True)
        pending = 0
        running = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "k": 0}
        for x, attn, y in iter_batches(examples, cfg.micro_batch, tok.pad_token_id, cfg.seq_len):
            with torch.no_grad():
                t_logits = teacher(x, attention_mask=attn).logits
            s_logits = student(x, attention_mask=attn).logits
            loss, kl, ce, n = kd_loss(s_logits, t_logits, y,
                                      alpha=cfg.kd_alpha, temperature=cfg.kd_temperature,
                                      chunk=cfg.kl_chunk)
            if n == 0:
                del t_logits, s_logits
                continue
            (loss / cfg.grad_accum).backward()
            del t_logits, s_logits
            running["loss"] += float(loss.detach()); running["kl"] += kl
            running["ce"] += ce; running["k"] += 1
            pending += 1
            if pending >= cfg.grad_accum:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                pending = 0; step += 1
                if step % 5 == 0:
                    k = max(running["k"], 1)
                    print(f"[{args.arm}] step {step}/{total_steps}  loss={running['loss']/k:.4f}  "
                          f"kl={running['kl']/k:.4f}  ce={running['ce']/k:.4f}", flush=True)
                    running = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "k": 0}

    out = cfg.student_out(args.arm)
    if cfg.gradient_checkpointing:
        student.gradient_checkpointing_disable()
    student.config.use_cache = True
    student.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    # Safeguard: some bf16 + checkpointing combinations have dropped config.json on save.
    if not (out / "config.json").exists():
        AutoConfig.from_pretrained(cfg.student).save_pretrained(out)
    if not (out / "generation_config.json").exists():
        try:
            GenerationConfig.from_pretrained(cfg.student).save_pretrained(out)
        except Exception:
            pass
    torch.cuda.synchronize()
    log_phase("train_" + args.arm, cfg.out_dir, time.time() - _t0,
              peak_vram_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
              extra={"traces": len(examples), "epochs": cfg.epochs})
    print(f"DONE [{args.arm}]: checkpoint saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
