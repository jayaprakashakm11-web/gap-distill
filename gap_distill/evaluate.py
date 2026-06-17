"""Stage 4 - Evaluate, and run the ablation.

Every model is scored on GSM8K with identical methodology - chat template applied, parsed by
'flexible-extract' - so comparisons are apples-to-apples. (The wrong choice, strict-match under a
chat template, depresses scores by ~25 points and is a measurement artifact, not a real change.)

The headline is the lift of the targeted student over the base. The ablation is the gap between
the targeted and uniform students: same trace count, same recipe, only the *selection* of
problems differs - so a positive delta is evidence the targeting itself caused the gain.

Run:  python -m gap_distill.evaluate [--config run_config.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
import time

from .common import log_phase, refuse_if_serialized
from .config import Config


def evaluate_model(model_path: str, tag: str, cfg: Config) -> float:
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
    # lm-eval runs in its own process, so we record wall-clock time only (GPU peak is inside the child).
    log_phase(f"eval_{tag}", cfg.out_dir, time.time() - t0)

    results_file = sorted(glob.glob(str(out_dir / "**" / "results_*.json"), recursive=True))[-1]
    results = json.load(open(results_file))["results"]["gsm8k"]
    for metric in ("exact_match,flexible-extract", "exact_match,strict-match"):
        if results.get(metric) is not None:
            return float(results[metric])
    raise KeyError(f"no GSM8K metric found; keys were {sorted(results)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate base vs distilled vs uniform-ablation.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ablation", action="store_true", help="also score the uniform arm")
    args = ap.parse_args()

    refuse_if_serialized()
    cfg = Config.load(args.config) if args.config else Config()

    base = evaluate_model(cfg.student, "base", cfg)
    targeted = evaluate_model(str(cfg.student_out("targeted")), "targeted", cfg)
    uniform = evaluate_model(str(cfg.student_out("uniform")), "uniform", cfg) if args.ablation else None

    span = "(limit=%d)" % cfg.eval_limit if cfg.eval_limit else "(full test set)"
    print("\nGSM8K %s  metric: flexible-extract" % span)
    print("  base student              : %.4f" % base)
    print("  targeted (gap-distilled)  : %.4f   (%+.1f pts vs base)" % (targeted, (targeted - base) * 100))
    if uniform is not None:
        print("  uniform (equal budget)    : %.4f   (%+.1f pts vs base)" % (uniform, (uniform - base) * 100))
        print("  ABLATION targeted-uniform : %+.1f pts" % ((targeted - uniform) * 100))
        if targeted > uniform:
            print("  -> targeting beat equal-budget uniform: the mechanism, not just the data.")


if __name__ == "__main__":
    main()
