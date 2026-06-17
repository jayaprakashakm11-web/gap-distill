"""Helpers shared across stages: seeding, GSM8K answer parsing and verification, the chat
prompt template, and a model loader. Kept dependency-light so the parsing logic can be unit
tested without a GPU.
"""
from __future__ import annotations

import os
import random
import re
import sys

# The instruction is identical in mining, generation, and (implicitly) evaluation, so the
# student always sees the same task framing and final-answer format it is later tested on.
INSTRUCTION = (
    "Solve the following grade-school math problem. Reason step by step, then give the final "
    "numeric answer on its own line in the form '#### <number>'.\n\nProblem: {q}"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def refuse_if_serialized() -> None:
    """Generation and training must run async; the serialize-kernel debug flag would make them
    crawl. Stages call this so a stray environment variable fails fast instead of silently."""
    if os.environ.get("AMD_SERIALIZE_KERNEL"):
        print("ERROR: AMD_SERIALIZE_KERNEL is set; unset it before running this stage.")
        sys.exit(2)


def gold_answer(answer_text: str) -> str | None:
    """Pull the reference answer out of a GSM8K answer field, which ends in '#### <number>'."""
    m = re.search(r"####\s*([-0-9,.]+)", answer_text)
    return m.group(1).replace(",", "").strip().rstrip(".") if m else None


def predicted_answer(generated_text: str) -> str | None:
    """Extract a model's final answer: prefer the '#### <number>' marker, else the last number
    in the text. The last-number fallback mirrors the eval harness's 'flexible-extract'."""
    m = re.search(r"####\s*([-0-9,.]+)", generated_text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", generated_text)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else None


def answers_match(a: str | None, b: str | None) -> bool:
    """Numeric equality with a small tolerance, so '20', '20.0' and '20.00' all agree."""
    try:
        return abs(float(a) - float(b)) < 1e-4
    except (TypeError, ValueError):
        return False


def chat_prompt(tokenizer, question: str) -> str:
    """Render the question through the model's chat template, ready for generation. Using the
    same template at train and eval time avoids a format mismatch that silently hurts accuracy."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(q=question)}],
        add_generation_prompt=True,
        tokenize=False,
    )


def load_causal_lm(model_id: str, attn_implementation: str, *, for_generation: bool):
    """Load a model and tokenizer with the settings every stage shares. Generation needs
    left-padding (so the newest token is always at the right edge); training does not."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if for_generation:
        tokenizer.padding_side = "left"

    # Newer transformers renamed torch_dtype -> dtype; try the new name, fall back to the old.
    kwargs = dict(low_cpu_mem_usage=True, attn_implementation=attn_implementation)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)
    model = model.to("cuda:0")
    return model, tokenizer


# --- per-phase GPU accounting -------------------------------------------------------------
# Every stage wraps its real work in phase_meter, which records the phase's wall-clock time and
# its own peak GPU memory to <out_dir>/phases.jsonl. Because each stage runs as a separate
# process, resetting the peak at the start measures only this phase, with no carry-over.

def log_phase(name: str, out_dir: str, seconds: float, peak_vram_gib=None, extra: dict | None = None):
    import json
    from pathlib import Path
    rec = {"phase": name, "seconds": round(seconds, 1)}
    if peak_vram_gib is not None:
        rec["peak_vram_gib"] = round(peak_vram_gib, 2)
    if extra:
        rec.update(extra)
    path = Path(out_dir) / "phases.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    vram = f"  peak {rec['peak_vram_gib']} GiB" if "peak_vram_gib" in rec else ""
    print(f"[phase] {name}: {rec['seconds']}s{vram}", flush=True)
    return rec


def phase_meter(name: str, out_dir: str, extra_fn=None):
    """Context manager: time a phase and record its peak GPU memory. extra_fn(), if given, is
    called at the end and its dict (e.g. generation attempt counts) is added to the record."""
    import time
    from contextlib import contextmanager

    @contextmanager
    def _cm():
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            log_phase(name, out_dir, time.time() - t0, peak_vram_gib=peak,
                      extra=extra_fn() if extra_fn else None)

    return _cm()

