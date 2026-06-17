"""Command-line entry point.

Each stage loads multi-billion-parameter models onto the GPU. Running them all in one process
would fragment GPU memory and let one model's state contaminate another's measurement, so the
orchestrator runs each stage as its own subprocess: when a stage exits, the OS reclaims all of
its GPU memory before the next begins. This is the clean version of that isolation - the same
guarantee you would get by typing each command yourself in a terminal.

Examples:
    python -m gap_distill.run all                       # full pipeline, with ablation
    python -m gap_distill.run mine                      # just stage 1
    python -m gap_distill.run traces --arm targeted     # just one generation arm
    python -m gap_distill.run all --smoke               # tiny end-to-end validation
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from .config import Config

STAGES = ("mine", "traces", "train", "evaluate", "cost")


def _clean_env() -> dict:
    """A child environment with the serialize-kernel debug flag stripped (it would make GPU
    work crawl), used for all async stages."""
    env = {k: v for k, v in os.environ.items() if k != "AMD_SERIALIZE_KERNEL"}
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _spawn(module: str, extra: list[str], config_path: str) -> None:
    cmd = [sys.executable, "-m", f"gap_distill.{module}", "--config", config_path, *extra]
    print(f"\n=== {module} {' '.join(extra)} ===", flush=True)
    result = subprocess.run(cmd, env=_clean_env())
    if result.returncode != 0:
        raise SystemExit(f"stage '{module}' failed with exit code {result.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the gap-targeted distillation pipeline.")
    ap.add_argument("stage", choices=("all", *STAGES))
    ap.add_argument("--config", default=None, help="path to a Config JSON; created if absent")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run for validation")
    ap.add_argument("--arm", choices=["targeted", "uniform"], help="for the traces/train stages")
    ap.add_argument("--no-ablation", action="store_true", help="skip the uniform arm in 'all'")
    args, passthrough = ap.parse_known_args()

    # Materialise a config file so every subprocess reads identical settings.
    config_path = args.config or "run_config.json"
    if args.config and os.path.exists(args.config):
        cfg = Config.load(args.config)
    else:
        cfg = Config()
        if args.smoke:
            cfg.smoke()
        cfg.save(config_path)
    print(f"config: {config_path}  (out_dir={cfg.out_dir}, smoke={args.smoke})")

    if args.stage != "all":
        extra = passthrough[:]
        if args.arm:
            extra += ["--arm", args.arm]
        _spawn(args.stage, extra, config_path)
        return

    # Full pipeline.
    cfg.p("phases.jsonl").unlink(missing_ok=True)   # fresh per-phase GPU log for this run
    _spawn("mine", [], config_path)
    _spawn("traces", ["--arm", "targeted"], config_path)
    _spawn("train", ["--arm", "targeted"], config_path)
    if not args.no_ablation:
        # Cap the uniform arm to the targeted arm's verified-trace count for an equal-budget test.
        n_targeted = sum(1 for line in open(cfg.traces_path("targeted")) if line.strip())
        _spawn("traces", ["--arm", "uniform", "--target", str(n_targeted)], config_path)
        _spawn("train", ["--arm", "uniform"], config_path)
    _spawn("evaluate", ["--ablation"] if not args.no_ablation else [], config_path)
    _spawn("cost", [], config_path)

    from .report import summarize
    summarize(cfg.out_dir)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
