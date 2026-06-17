"""Stage 1 - Mine the gap.

Run the base student over GSM8K-train with greedy decoding and record which problems it fails.
Greedy (not sampled) is deliberate: it measures whether the student can *reliably* solve a
problem, not whether it can get lucky. The failures become the targeted prompt set - the
capability gap, made concrete. A uniformly sampled set is also written, to seed the ablation.

Run:  python -m gap_distill.mine [--config run_config.json]
"""
from __future__ import annotations

import argparse
import json
import random

from .common import (INSTRUCTION, answers_match, chat_prompt, gold_answer, load_causal_lm,
                     phase_meter, predicted_answer, refuse_if_serialized, set_seed)
from .config import Config


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine the student's failures on GSM8K-train.")
    ap.add_argument("--config", default=None, help="path to a saved Config JSON")
    args = ap.parse_args()

    refuse_if_serialized()
    cfg = Config.load(args.config) if args.config else Config()
    set_seed(cfg.seed)

    import torch
    from datasets import load_dataset

    with phase_meter("mine", cfg.out_dir):
        model, tok = load_causal_lm(cfg.student, cfg.attn_implementation, for_generation=True)
        model.eval()

        data = load_dataset("gsm8k", "main", split="train").shuffle(seed=cfg.seed)
        n = min(cfg.n_score_problems, len(data))

        scored = []
        correct = 0
        for start in range(0, n, cfg.gen_batch_size):
            rows = [data[i] for i in range(start, min(start + cfg.gen_batch_size, n))]
            prompts = [chat_prompt(tok, r["question"]) for r in rows]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                      max_length=768, add_special_tokens=False).to("cuda:0")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=cfg.score_max_new_tokens,
                                     do_sample=False, temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id, use_cache=True)
            prompt_len = enc.input_ids.shape[1]
            for k, row in enumerate(rows):
                text = tok.decode(out[k][prompt_len:], skip_special_tokens=True).strip()
                gold = gold_answer(row["answer"])
                ok = answers_match(predicted_answer(text), gold)
                correct += int(ok)
                scored.append({"question": row["question"], "gold": gold, "correct": bool(ok)})
            print(f"scored {len(scored)}/{n}  solve_rate={correct / max(len(scored), 1):.3f}", flush=True)

        with open(cfg.scored_path, "w") as f:
            for s in scored:
                f.write(json.dumps(s) + "\n")

        failures = [s for s in scored if not s["correct"] and s["gold"] is not None]
        everything = [s for s in scored if s["gold"] is not None]
        random.shuffle(everything)
        _write_prompts(cfg.targeted_prompts, failures)
        _write_prompts(cfg.uniform_prompts, everything)

    print(f"DONE: solve_rate={correct / max(len(scored), 1):.1%}  "
          f"failures(targeted pool)={len(failures)}  uniform pool={len(everything)}", flush=True)


def _write_prompts(path, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({"question": r["question"], "gold": r["gold"]}) + "\n")


if __name__ == "__main__":
    main()
