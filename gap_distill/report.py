"""Summarise per-phase GPU usage from <out_dir>/phases.jsonl into a slide-ready table.

Run:  python -m gap_distill.report [--config run_config.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config


def summarize(out_dir: str, n_gpus: int = 1) -> None:
    path = Path(out_dir) / "phases.jsonl"
    if not path.exists():
        print(f"no phase log at {path} - run some stages first.")
        return
    rows = [json.loads(l) for l in open(path) if l.strip()]

    print("\nGPU usage by phase  (single run; generation phases vary with the teacher accept rate)")
    head = f"{'phase':<18}{'time (min)':>11}{'peak VRAM':>13}   notes"
    print(head)
    print("-" * (len(head) + 6))
    total = 0.0
    for r in rows:
        total += r["seconds"]
        vram = f"{r['peak_vram_gib']:.1f} GiB" if "peak_vram_gib" in r else "(in child)"
        note = ""
        if "accept_rate" in r:
            note = f"kept {r.get('kept')} / {r.get('attempts')} attempts ({r['accept_rate']:.0%})"
        elif "traces" in r:
            note = f"{r['traces']} traces x {r.get('epochs', '?')} epochs"
        print(f"{r['phase']:<18}{r['seconds'] / 60:>11.1f}{vram:>13}   {note}")
    print("-" * (len(head) + 6))
    print(f"{'TOTAL':<18}{total / 60:>11.1f}")
    print(f"\nGPU-hours: {total / 3600 * n_gpus:.2f}  ({n_gpus} GPU x {total / 3600:.2f} h wall-clock)")
    print("Peak VRAM reported is PyTorch-allocated; a GPU monitor will show somewhat more (reserved).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarise per-phase GPU usage.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-gpus", type=int, default=1)
    args = ap.parse_args()
    cfg = Config.load(args.config) if args.config else Config()
    summarize(cfg.out_dir, args.n_gpus)


if __name__ == "__main__":
    main()
