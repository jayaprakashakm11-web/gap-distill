"""Compute the hackathon submission metrics in one place:

    - Tokens used for a couple of example scenarios   (live: input + output token counts)
    - End-to-end latency                              (live: seconds to answer one problem)
    - Training time                                   (from phases.jsonl)
    - GPU usage including memory                      (live distilled load/inference peak + phase peaks)

Live metrics load the distilled checkpoint and run a few problems; training time and per-phase peak
memory are read from <out_dir>/phases.jsonl (written by the pipeline). Results print as a table and
are saved to submission_metrics.json plus a paste-ready submission_metrics.md for the slide deck.

Run:  python -m gap_distill.report_metrics                 # live + phases.jsonl
      python -m gap_distill.report_metrics --no-live       # phases.jsonl only (no GPU needed)
      python -m gap_distill.report_metrics --model PATH    # measure a specific checkpoint
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import chat_prompt, load_causal_lm, predicted_answer, refuse_if_serialized
from .config import Config

# A couple of representative example scenarios (cross-category counting word problems).
EXAMPLE_SCENARIOS = [
    "Shawnda charges 25 cents per tire to inflate. 5 bicycles come for both tires, 3 tricycles "
    "come for all their tires, and 1 unicycle comes. How many dollars did she make?",
    "A bakery sold 3 dozen muffins in the morning and 5 more in the afternoon. How many muffins "
    "did it sell in total?",
]


def measure_live(model_path: str, cfg: Config, scenarios) -> dict:
    """Load the distilled model and measure per-scenario tokens, latency, and GPU memory."""
    import time
    import torch

    torch.cuda.reset_peak_memory_stats()
    model, tok = load_causal_lm(model_path, cfg.attn_implementation, for_generation=True)
    model.eval()
    load_vram = torch.cuda.memory_allocated() / 2 ** 30

    # Warm-up so the first scenario isn't penalised by lazy CUDA/kernel init.
    warm = tok(chat_prompt(tok, scenarios[0]), return_tensors="pt",
               add_special_tokens=False).to(model.device)
    with torch.no_grad():
        model.generate(**warm, max_new_tokens=8, do_sample=False, temperature=None, top_p=None,
                       top_k=None, pad_token_id=tok.pad_token_id, use_cache=True)

    torch.cuda.reset_peak_memory_stats()
    rows = []
    for q in scenarios:
        enc = tok(chat_prompt(tok, q), return_tensors="pt",
                  add_special_tokens=False).to(model.device)
        in_tok = int(enc.input_ids.shape[1])
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg.score_max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        out_tok = int(out.shape[1] - in_tok)
        rows.append({"input_tokens": in_tok, "output_tokens": out_tok,
                     "latency_s": round(dt, 2), "decode_tok_s": round(out_tok / max(dt, 1e-6), 1)})

    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    mean_lat = round(sum(r["latency_s"] for r in rows) / len(rows), 2)
    mean_tok_s = round(sum(r["decode_tok_s"] for r in rows) / len(rows), 1)
    return {"distilled_load_gib": round(load_vram, 2), "inference_peak_gib": round(peak, 2),
            "mean_latency_s": mean_lat, "mean_decode_tok_s": mean_tok_s, "scenarios": rows}


def read_phases(out_dir: str) -> dict:
    """Pull training time and per-phase peak memory out of phases.jsonl, if present."""
    p = Path(out_dir) / "phases.jsonl"
    if not p.exists():
        return {}
    recs = [json.loads(l) for l in open(p) if l.strip()]
    by = {r["phase"]: r for r in recs}
    train_phases = {k: v for k, v in by.items() if k.startswith("train")}
    out = {
        "training": {k: {"minutes": round(v["seconds"] / 60, 1),
                         "peak_vram_gib": v.get("peak_vram_gib")} for k, v in train_phases.items()},
        "peak_vram_by_phase": {k: v.get("peak_vram_gib") for k, v in by.items()
                               if v.get("peak_vram_gib") is not None},
        "total_gpu_hours": round(sum(r["seconds"] for r in recs) / 3600, 2),
    }
    return out


def count_training_tokens(cfg: Config) -> dict | None:
    """Count the fine-tuning tokens, exactly as training tokenises them (reuses build_examples).

    Reports, per arm:
      processed_tokens   - total tokens the student ran a forward/backward pass over (per epoch)
      completion_tokens  - the answer tokens loss was actually computed on (the -100 mask keeps
                           question tokens out), i.e. the real supervision signal
      token_passes       - processed_tokens x epochs (the honest 'fine-tuning tokens' figure)
    Needs only the tokenizer (no GPU). Returns None if traces or the tokenizer aren't available.
    """
    try:
        from transformers import AutoTokenizer
        from .train import build_examples
    except Exception:
        return None

    traces = cfg.traces_path("targeted")
    if not Path(traces).exists():
        return None
    try:
        tok = AutoTokenizer.from_pretrained(cfg.student)
    except Exception:
        return None

    examples = build_examples(traces, tok, cfg.seq_len)
    if not examples:
        return None
    processed = sum(len(ids) for ids, _ in examples)
    completion = sum(sum(1 for l in labels if l != -100) for _, labels in examples)
    return {
        "verified_traces": len(examples),
        "processed_tokens": processed,
        "completion_tokens": completion,
        "prompt_tokens": processed - completion,
        "mean_completion_per_trace": round(completion / len(examples), 1),
        "epochs": cfg.epochs,
        "token_passes": processed * cfg.epochs,
        "completion_passes": completion * cfg.epochs,
    }


def render(metrics: dict) -> str:
    """Build the human-readable report and the paste-ready snippet."""
    lines, snippet = [], []
    lines.append("\n=== Submission metrics ===")

    live = metrics.get("live")
    if live:
        lines.append("\nTokens used (example scenarios):")
        for i, r in enumerate(live["scenarios"], 1):
            lines.append(f"  scenario {i}: {r['input_tokens']} in / {r['output_tokens']} out "
                         f"({r['latency_s']}s, {r['decode_tok_s']} tok/s)")
        lines.append(f"\nEnd-to-end latency (distilled, greedy): "
                     f"{live['mean_latency_s']} s / answer  (~{live['mean_decode_tok_s']} tok/s decode)")
        lines.append(f"\nGPU memory (distilled): load {live['distilled_load_gib']} GiB  |  "
                     f"inference peak {live['inference_peak_gib']} GiB")
        s0 = live["scenarios"][0]
        snippet.append(f"Tokens (scenario 1): {s0['input_tokens']} in / {s0['output_tokens']} out")
        snippet.append(f"End-to-end latency: ~{live['mean_latency_s']} s / answer")
        snippet.append(f"GPU memory: distilled {live['distilled_load_gib']} GiB load / "
                       f"{live['inference_peak_gib']} GiB inference peak")

    ph = metrics.get("phases", {})
    if ph.get("training"):
        lines.append("\nTraining time (from phases.jsonl):")
        for name, v in ph["training"].items():
            peak = f", peak {v['peak_vram_gib']} GiB" if v["peak_vram_gib"] is not None else ""
            lines.append(f"  {name}: {v['minutes']} min{peak}")
        tgt = ph["training"].get("train_targeted")
        if tgt:
            snippet.append(f"Training time: ~{tgt['minutes']} min (1 GPU)")
            if tgt["peak_vram_gib"] is not None:
                snippet.append(f"Training peak VRAM: {tgt['peak_vram_gib']} GiB")
    if ph.get("peak_vram_by_phase"):
        lines.append("\nPeak VRAM by phase:")
        for k, v in ph["peak_vram_by_phase"].items():
            lines.append(f"  {k}: {v} GiB")
    if ph.get("total_gpu_hours") is not None:
        lines.append(f"\nPipeline total: {ph['total_gpu_hours']} GPU-hours")

    tt = metrics.get("training_tokens")
    if tt:
        lines.append("\nTraining data (fine-tuning tokens):")
        lines.append(f"  verified traces: {tt['verified_traces']}")
        lines.append(f"  processed / epoch: {tt['processed_tokens']:,} tokens "
                     f"(prompt {tt['prompt_tokens']:,} + completion {tt['completion_tokens']:,})")
        lines.append(f"  trained-on (completion): {tt['completion_tokens']:,} tokens "
                     f"(~{tt['mean_completion_per_trace']}/trace)")
        lines.append(f"  x {tt['epochs']} epochs: {tt['token_passes']:,} token-passes "
                     f"(completion: {tt['completion_passes']:,})")
        snippet.append(f"Fine-tuning data: ~{tt['processed_tokens'] // 1000}k tokens across "
                       f"{tt['verified_traces']} verified traces "
                       f"(~{tt['completion_tokens'] // 1000}k completion)")
        snippet.append(f"Token-passes: ~{tt['token_passes'] // 1000}k over {tt['epochs']} epochs")

    if not live and not ph and not metrics.get("training_tokens"):
        lines.append("\n(no live measurement and no phases.jsonl found - run the pipeline first, "
                     "or drop --no-live to measure latency/tokens on the distilled checkpoint)")

    lines.append("\n--- paste-ready for the deck ---")
    lines.extend("  " + s for s in snippet)
    lines.append("(peak VRAM is PyTorch-allocated; a GPU monitor shows somewhat more, reserved)\n")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Report the hackathon submission metrics.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="checkpoint to measure (default: distilled targeted)")
    ap.add_argument("--no-live", action="store_true", help="skip GPU measurement; use phases.jsonl only")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    metrics = {"phases": read_phases(cfg.out_dir), "training_tokens": count_training_tokens(cfg)}

    if not args.no_live:
        refuse_if_serialized()
        model_path = args.model or str(cfg.student_out("targeted"))
        metrics["live"] = measure_live(model_path, cfg, EXAMPLE_SCENARIOS)

    report = render(metrics)
    print(report)

    out_json = Path(cfg.out_dir) / "submission_metrics.json"
    out_md = Path(cfg.out_dir) / "submission_metrics.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2))
    out_md.write_text(report)
    print(f"saved -> {out_json}\nsaved -> {out_md}")


if __name__ == "__main__":
    main()
