# Gap-Targeted Distillation

Compress a 7B teacher's reasoning into a 1.5B student by **mining the student's failures**,
distilling the teacher's **verified** solutions into exactly those failures, and **proving** the
gain with a controlled ablation. The result is a small model that reasons close to the large one
on the targeted task, at roughly a fifth of the memory.

## Why it works (one line)

Distillation only moves the student where it disagrees with the teacher; everywhere else the
gradient is near zero. The student's failures are precisely where that disagreement is largest, so
concentrating verified teacher reasoning there is where the training budget does the most work.

## Pipeline

```
mine      -> find the GSM8K-train problems the base student gets wrong   (greedy decode)
traces    -> teacher solves those; keep only correct ones                (rejection sampling)
train     -> distil the verified traces into the student                 (KL + CE, T=2, full FT)
evaluate  -> base vs targeted vs uniform-ablation                        (flexible-extract metric)
cost      -> memory and decode throughput                                (differential timing)
```

## How to run

Each stage runs as its own process so GPU memory is reclaimed between stages.

```bash
# full pipeline (with the ablation), writes a run_config.json you can archive
python -m gap_distill.run all

# tiny end-to-end validation in a few minutes
python -m gap_distill.run all --smoke

# individual stages
python -m gap_distill.run mine
python -m gap_distill.run traces --arm targeted
python -m gap_distill.run train  --arm targeted
python -m gap_distill.run evaluate --ablation
python -m gap_distill.run cost
```

In a notebook, the same commands run with a leading `!`, or import the functions directly
(`from gap_distill.train import kd_loss`).

## Measuring GPU usage

Every stage records its wall-clock time and peak GPU memory to `<out_dir>/phases.jsonl`. After a
run, print the per-phase table (and total GPU-hours):

```bash
python -m gap_distill.report                 # uses run_config.json
python -m gap_distill.report --n-gpus 1
```

The generation phases (`traces`) also log how many attempts it took to collect the verified
traces, since the teacher's accept rate is what drives their cost. Peak VRAM is the PyTorch
*allocated* figure (what the work needed); a GPU monitor shows somewhat more (reserved cache).
A `python -m gap_distill.run all` prints this table automatically when it finishes.

## Design decisions, and why

- **Subprocess isolation between stages.** Each stage loads multi-billion-parameter models. Running
  them in one process fragments GPU memory and lets one model's state contaminate another's
  measurement. Separate processes mean the OS reclaims all GPU memory between stages.
- **Verified traces (rejection sampling).** Distilling the teacher's *wrong* solutions would teach
  confident wrong reasoning. Keeping only correct traces guarantees every gradient step pushes
  toward correct reasoning. It also acts as an implicit difficulty curriculum.
- **Full vocabulary KL over the shared head.** Teacher and student vocabularies differ slightly, so
  KL is defined only over the shared tokens (`min(...)` slice).
- **Temperature T = 2 with a T^2 factor.** T>1 exposes the teacher's relative confidence over
  alternatives ("dark knowledge"); the T^2 factor keeps the soft term's gradient balanced against
  the hard cross-entropy term.
- **Full fine-tuning, gentle LR, few epochs.** Full fine-tuning beat a low-rank adapter on the
  reasoning axis; a low learning rate and two epochs limit forgetting of untargeted skills.
- **flexible-extract metric with the chat template.** The alternative (strict-match under a chat
  template) depresses GSM8K scores by ~25 points and is a measurement artifact. Base and distilled
  models are scored identically so comparisons are fair.
- **Equal-budget ablation.** The uniform arm trains on the same number of verified traces drawn
  from random problems; only the selection differs, so a positive targeted-minus-uniform delta
  isolates the targeting mechanism rather than data volume.

## Layout

```
gap_distill/
  config.py     all settings in one dataclass (saved to / loaded from JSON)
  common.py     seeding, answer parsing and verification, chat prompt, model loader
  mine.py       stage 1 - mine the student's failures
  traces.py     stage 2 - generate and verify teacher traces
  train.py      stage 3 - the KD loss and training loop
  evaluate.py   stage 4 - evaluation and ablation
  cost.py       stage 5 - memory and throughput benchmark
  run.py        CLI orchestrator
  tests/        unit tests for parsing, verification, config, and the KD-loss maths
```

## Environment

AMD MI300X (ROCm) or any CUDA GPU. `transformers`, `datasets`, `accelerate`, and a matching
`torch`. Evaluation uses a built-in scorer by default (no extra package); `lm-eval` is optional and
only needed if you pass `--use-lm-eval` for leaderboard-comparable numbers. If a GPU kernel errors
on attention, set `attn_implementation="eager"` in the config.
```
