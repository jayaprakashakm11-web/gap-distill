"""Stage 2 - Generate and verify teacher traces (rejection sampling).

The teacher solves each mined problem step by step; a solution is kept only if its final answer
matches the known answer. The student therefore learns from nothing but verified-correct
reasoning. Sampling (not greedy) lets the teacher find a correct path on harder problems across
attempts.

Run:  python -m gap_distill.traces --arm targeted --target 400 [--config run_config.json]
"""
from __future__ import annotations

import argparse
import json

from .common import (INSTRUCTION, answers_match, gold_answer, load_causal_lm, phase_meter,
                     predicted_answer, refuse_if_serialized, set_seed)
from .config import Config


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate verified teacher traces for one arm.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", required=True, choices=["targeted", "uniform"])
    ap.add_argument("--target", type=int, default=None, help="override verified-trace count")
    args = ap.parse_args()

    refuse_if_serialized()
    cfg = Config.load(args.config) if args.config else Config()
    set_seed(cfg.seed)

    import torch

    prompts_path = cfg.targeted_prompts if args.arm == "targeted" else cfg.uniform_prompts
    prompts = [json.loads(l) for l in open(prompts_path) if l.strip()]
    target = args.target if args.target is not None else cfg.trace_target

    model, tok = load_causal_lm(cfg.teacher, cfg.attn_implementation, for_generation=True)
    model.eval()

    out_path = cfg.traces_path(args.arm)
    m = {"kept": 0, "seen": 0}
    meter = phase_meter("traces_" + args.arm, cfg.out_dir,
                        extra_fn=lambda: {"kept": m["kept"], "attempts": m["seen"],
                                          "accept_rate": round(m["kept"] / max(m["seen"], 1), 3)})
    with meter:
        model, tok = load_causal_lm(cfg.teacher, cfg.attn_implementation, for_generation=True)
        model.eval()
        with open(out_path, "w") as fout:
            for start in range(0, len(prompts), cfg.gen_batch_size):
                if m["kept"] >= target:
                    break
                batch = prompts[start:start + cfg.gen_batch_size]
                users = [INSTRUCTION.format(q=b["question"]) for b in batch]
                chats = [tok.apply_chat_template([{"role": "user", "content": u}],
                                                 add_generation_prompt=True, tokenize=False)
                         for u in users]
                enc = tok(chats, return_tensors="pt", padding=True, truncation=True,
                          max_length=768, add_special_tokens=False).to("cuda:0")
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=cfg.gen_max_new_tokens, do_sample=True,
                                         temperature=cfg.gen_temperature, top_p=cfg.gen_top_p,
                                         pad_token_id=tok.pad_token_id, use_cache=True)
                prompt_len = enc.input_ids.shape[1]
                for k, b in enumerate(batch):
                    text = tok.decode(out[k][prompt_len:], skip_special_tokens=True).strip()
                    m["seen"] += 1
                    if text and answers_match(predicted_answer(text), b["gold"]):  # verification gate
                        fout.write(json.dumps({"user": users[k], "assistant": text}) + "\n")
                        fout.flush()
                        m["kept"] += 1
                        if m["kept"] >= target:
                            break
                print(f"[{args.arm}] kept={m['kept']}/{target}  attempts={m['seen']}  "
                      f"accept_rate={m['kept'] / max(m['seen'], 1):.3f}", flush=True)

    print(f"DONE [{args.arm}]: kept {m['kept']} verified traces from {m['seen']} attempts "
          f"({m['kept'] / max(m['seen'], 1):.1%}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
