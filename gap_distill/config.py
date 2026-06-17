"""Single source of truth for every knob in the pipeline.

Holding all settings in one dataclass (saved to / loaded from JSON) means every stage reads
identical configuration, and a run is fully described by one file you can archive or diff.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path


@dataclass
class Config:
    # --- models (teacher is used only at build time; the student is what we ship) ---
    teacher: str = "Qwen/Qwen2.5-7B-Instruct"
    student: str = "Qwen/Qwen2.5-1.5B-Instruct"

    # --- reproducibility and runtime ---
    seed: int = 1234
    attn_implementation: str = "sdpa"      # fall back to "eager" if the GPU kernel errors
    seq_len: int = 1024

    # --- stage 1: mining the gap ---
    n_score_problems: int = 1500           # how many GSM8K-train problems the student attempts
    score_max_new_tokens: int = 400

    # --- stage 2: verified trace generation (rejection sampling) ---
    trace_target: int = 400                # verified traces to keep per arm
    gen_batch_size: int = 16
    gen_max_new_tokens: int = 512
    gen_temperature: float = 0.7           # sampled, so the teacher can find a path on hard items
    gen_top_p: float = 0.95

    # --- stage 3: distillation training ---
    micro_batch: int = 8
    grad_accum: int = 2                    # effective batch = micro_batch * grad_accum
    epochs: int = 2                        # kept low to limit forgetting of untargeted skills
    lr: float = 1e-5                       # gentle, for the same reason
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    kd_alpha: float = 0.5                  # loss = alpha * T^2 * KL + (1 - alpha) * CE
    kd_temperature: float = 2.0            # >1 exposes the teacher's "dark knowledge"
    kl_chunk: int = 4096                   # tokens per chunk when summing KL, to bound memory
    gradient_checkpointing: bool = True

    # --- stage 4: evaluation ---
    eval_limit: int | None = None          # None = full GSM8K test set

    # --- stage 5: cost benchmark ---
    cost_prompt_tokens: int = 512
    cost_long_new: int = 256
    cost_short_new: int = 64
    cost_batches: tuple[int, ...] = (1, 8, 64)

    # --- where everything lives ---
    out_dir: str = "runs/gap_distill"

    # ---- derived paths (computed from out_dir) ----
    def p(self, *parts: str) -> Path:
        path = Path(self.out_dir).joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def scored_path(self) -> Path:          return self.p("scoring", "scored_train.jsonl")
    @property
    def targeted_prompts(self) -> Path:     return self.p("scoring", "prompts_targeted.jsonl")
    @property
    def uniform_prompts(self) -> Path:      return self.p("scoring", "prompts_uniform.jsonl")
    def traces_path(self, arm: str) -> Path: return self.p("traces", f"traces_{arm}.jsonl")
    def student_out(self, arm: str) -> Path: return self.p("checkpoints", f"student_{arm}")
    def eval_dir(self, tag: str) -> Path:    return self.p("eval", tag)

    # ---- persistence ----
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        data["cost_batches"] = tuple(data.get("cost_batches", (1, 8, 64)))
        return cls(**data)

    def smoke(self) -> "Config":
        """A tiny variant that runs the whole pipeline end to end in a few minutes."""
        self.n_score_problems = 120
        self.trace_target = 25
        self.epochs = 1
        self.eval_limit = 50
        self.cost_batches = (1, 8)
        return self
