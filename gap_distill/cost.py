"""Stage 5 - Cost benchmark.

Reports GPU memory and decode throughput for the teacher, the base student, and the distilled
student. Decode throughput is isolated by a differencing trick: time a long and a short
continuation from the same prompt and subtract, so the identical prompt-processing cost cancels
and only per-token decode time remains. The headline result is memory: the distilled 1.5B runs
at roughly a fifth of the teacher's footprint.

Run:  python -m gap_distill.cost [--config run_config.json]
"""
from __future__ import annotations

import argparse
import time

from .common import load_causal_lm, log_phase, refuse_if_serialized
from .config import Config


def benchmark(model_path: str, cfg: Config) -> dict:
    import torch

    model, tok = load_causal_lm(model_path, cfg.attn_implementation, for_generation=True)
    model.eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    load_vram = torch.cuda.memory_allocated() / 2 ** 30

    def timed(batch: int, new_tokens: int) -> float:
        ids = torch.randint(0, 30000, (batch, cfg.cost_prompt_tokens), device="cuda:0")
        attn = torch.ones_like(ids)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            model.generate(ids, attention_mask=attn, max_new_tokens=new_tokens,
                          min_new_tokens=new_tokens, do_sample=False,
                          temperature=None, top_p=None, top_k=None,
                          pad_token_id=tok.pad_token_id, use_cache=True)
        torch.cuda.synchronize()
        return time.time() - t0

    throughput = {}
    for batch in cfg.cost_batches:
        timed(batch, 8)  # warm-up
        t_long = timed(batch, cfg.cost_long_new)
        t_short = timed(batch, cfg.cost_short_new)
        tokens = batch * (cfg.cost_long_new - cfg.cost_short_new)
        throughput[batch] = round(tokens / max(t_long - t_short, 1e-6), 1)

    return {"load_vram_gib": round(load_vram, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "throughput_by_batch": throughput}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark memory and decode throughput.")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    refuse_if_serialized()
    cfg = Config.load(args.config) if args.config else Config()

    t0 = time.time()
    results = {
        "teacher (7B)": benchmark(cfg.teacher, cfg),
        "base (1.5B)": benchmark(cfg.student, cfg),
        "distilled (1.5B)": benchmark(str(cfg.student_out("targeted")), cfg),
    }
    log_phase("cost", cfg.out_dir, time.time() - t0)

    batches = sorted({b for r in results.values() for b in r["throughput_by_batch"]})
    header = "model".ljust(20) + "load VRAM".rjust(12) + "".join(("B=%d" % b).rjust(11) for b in batches)
    print("\n" + header)
    print("-" * len(header))
    for name, r in results.items():
        row = name.ljust(20) + ("%.1f GiB" % r["load_vram_gib"]).rjust(12)
        row += "".join(("%.0f" % r["throughput_by_batch"][b]).rjust(11) for b in batches)
        print(row)

    teacher, distilled = results["teacher (7B)"], results["distilled (1.5B)"]
    mem_ratio = teacher["load_vram_gib"] / max(distilled["load_vram_gib"], 1e-6)
    print("\nDistilled 1.5B uses %.1fx less memory than the teacher "
          "(~%.0fx more capacity per GPU)." % (mem_ratio, mem_ratio))


if __name__ == "__main__":
    main()
