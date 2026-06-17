"""Stage 4 - Evaluate, and run the ablation.

Every model is scored on the GSM8K test set with one consistent metric: the answer is parsed by
'flexible-extract' (the last number, falling back from the '#### <n>' marker) - the *same* metric
used during mining, so base, targeted, and uniform are compared apples-to-apples.

By default this uses a small built-in evaluator (no external dependency): it generates an answer
for each test problem and checks it. Pass --use-lm-eval to instead use the EleutherAI lm-eval
harness, which gives leaderboard-comparable numbers but must be installed (pip install lm-eval).

The headline is the lift of the targeted student over the base. The ablation is the gap between
the targeted and uniform students: same trace count, same recipe, only the *selection* of
problems differs - so a positive delta is evidence the targeting itself caused the gain.

Run:  python -m gap_distill.evaluate [--ablation] [--use-lm-eval] [--config run_config.json]
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import shutil
import subprocess
import sys
import time

from .common import (answers_match, chat_prompt, gold_answer, load_causal_lm, log_phase,
                     phase_meter, predicted_answer, refuse_if_serialized, set_seed)
from .config import Config


# --------------------------------------------------------------------------- built-in evaluator
def _generate(model, tok, questions, cfg):
    import torch
    preds = []
    for start in range(0, len(questions), cfg.gen_batch_size):
        batch = questions[start:start + cfg.gen_batch_size]
        prompts = [chat_prompt(tok, q) for q in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=768, add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg.score_max_new_tokens,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        plen = enc.input_ids.shape[1]
        for k in range(len(batch)):
            preds.append(tok.decode(out[k][plen:], skip_special_tokens=True))
    return preds


def score_builtin(model_path: str, tag: str, cfg: Config) -> float:
    """Generate over the GSM8K test set and score with the flexible-extract metric."""
    import torch
    from datasets import load_dataset

    data = load_dataset("gsm8k", "main", split="test")
    n = min(cfg.eval_limit, len(data)) if cfg.eval_limit else len(data)
    rows = [data[i] for i in range(n)]

    with phase_meter(f"eval_{tag}", cfg.out_dir):   # in-process now, so we capture peak VRAM too
        model, tok = load_causal_lm(model_path, cfg.attn_implementation, for_generation=True)
        model.eval()
        preds = _generate(model, tok, [r["question"] for r in rows], cfg)

    correct = sum(answers_match(predicted_answer(p), gold_answer(r["answer"]))
                  for p, r in zip(preds, rows))
    del model
    torch.cuda.empty_cache()
    return correct / max(len(rows), 1)


# --------------------------------------------------------------------------- lm-eval harness (opt-in)
def score_lm_eval(model_path: str, tag: str, cfg: Config) -> float:
    if importlib.util.find_spec("lm_eval") is None:
        raise SystemExit(
            "lm-eval is not installed. Either install it (pip install lm-eval) or drop the "
            "--use-lm-eval flag to use the built-in evaluator, which needs no extra package.")
    out_dir = cfg.eval_dir(tag)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "lm_eval", "--model", "hf",
           "--model_args", f"pretrained={model_path},dtype=bfloat16",
           "--tasks", "gsm8k", "--batch_size", "auto",
           "--apply_chat_template", "--fewshot_as_multiturn",
           "--output_path", str(out_dir), "--seed", str(cfg.seed)]
    if cfg.eval_limit:
        cmd += ["--limit", str(cfg.eval_limit)]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    log_phase(f"eval_{tag}", cfg.out_dir, time.time() - t0)   # harness runs in a child: time only

    results_file = sorted(glob.glob(str(out_dir / "**" / "results_*.json"), recursive=True))[-1]
    results = json.load(open(results_file))["results"]["gsm8k"]
    for metric in ("exact_match,flexible-extract", "exact_match,strict-match"):
        if results.get(metric) is not None:
            return float(results[metric])
    raise KeyError(f"no GSM8K metric found; keys were {sorted(results)}")


def evaluate_model(model_path: str, tag: str, cfg: Config, use_harness: bool) -> float:
    return score_lm_eval(model_path, tag, cfg) if use_harness else score_builtin(model_path, tag, cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate base vs distilled vs uniform-ablation.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ablation", action="store_true", help="also score the uniform arm")
    ap.add_argument("--use-lm-eval", action="store_true",
                    help="use the lm-eval harness (must be installed) instead of the built-in scorer")
    args = ap.parse_args()

    refuse_if_serialized()
    cfg = Config.load(args.config) if args.config else Config()
    set_seed(cfg.seed)

    base = evaluate_model(cfg.student, "base", cfg, args.use_lm_eval)
    targeted = evaluate_model(str(cfg.student_out("targeted")), "targeted", cfg, args.use_lm_eval)
    uniform = (evaluate_model(str(cfg.student_out("uniform")), "uniform", cfg, args.use_lm_eval)
               if args.ablation else None)

    metric = "lm-eval flexible-extract" if args.use_lm_eval else "built-in flexible-extract"
    span = "(limit=%d)" % cfg.eval_limit if cfg.eval_limit else "(full test set)"
    print("\nGSM8K %s  metric: %s" % (span, metric))
    print("  base student              : %.4f" % base)
    print("  targeted (gap-distilled)  : %.4f   (%+.1f pts vs base)" % (targeted, (targeted - base) * 100))
    if uniform is not None:
        print("  uniform (equal budget)    : %.4f   (%+.1f pts vs base)" % (uniform, (uniform - base) * 100))
        print("  ABLATION targeted-uniform : %+.1f pts" % ((targeted - uniform) * 100))
        if targeted > uniform:
            print("  -> targeting beat equal-budget uniform: the mechanism, not just the data.")


if __name__ == "__main__":
    main()
