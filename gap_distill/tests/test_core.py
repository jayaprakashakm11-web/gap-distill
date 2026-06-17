"""Unit tests for the parts that do not need a GPU: answer parsing, verification, config
round-trip, and the KD-loss maths (skipped automatically if torch is absent).

Run:  python -m pytest gap_distill/tests   (or: python -m gap_distill.tests.test_core)
"""
from __future__ import annotations

from gap_distill.common import answers_match, gold_answer, predicted_answer
from gap_distill.config import Config


def test_gold_answer_parsing():
    assert gold_answer("...\n#### 72") == "72"
    assert gold_answer("the total is #### 1,250 dollars") == "1250"
    assert gold_answer("no marker here") is None


def test_predicted_answer_prefers_marker_then_last_number():
    assert predicted_answer("steps...\n#### 18") == "18"
    assert predicted_answer("first 5 then 12 then 7") == "7"      # last-number fallback
    assert predicted_answer("about 3.50 total") == "3.50"
    assert predicted_answer("no digits at all") is None


def test_answers_match_is_numeric_with_tolerance():
    assert answers_match("20", "20.0")
    assert answers_match("1250", "1,250".replace(",", ""))
    assert not answers_match("20", "21")
    assert not answers_match(None, "20")
    assert not answers_match("twenty", "20")


def test_config_roundtrip(tmp_path=None):
    import tempfile, os
    cfg = Config(seed=7, trace_target=123, kd_temperature=3.0)
    d = tempfile.mkdtemp()
    path = os.path.join(d, "c.json")
    cfg.save(path)
    loaded = Config.load(path)
    assert loaded.seed == 7
    assert loaded.trace_target == 123
    assert loaded.kd_temperature == 3.0
    assert isinstance(loaded.cost_batches, tuple)


def test_smoke_shrinks_settings():
    cfg = Config().smoke()
    assert cfg.trace_target == 25 and cfg.epochs == 1 and cfg.eval_limit == 50


def test_kd_loss_behaviour():
    """If torch is available: identical logits give near-zero KL, and the prompt mask works."""
    try:
        import torch
    except ImportError:
        return  # environment without torch; skip silently
    from gap_distill.train import kd_loss

    torch.manual_seed(0)
    batch, seq, vocab = 2, 6, 50
    teacher = torch.randn(batch, seq, vocab)
    labels = torch.full((batch, seq), -100, dtype=torch.long)
    labels[:, 3:] = torch.randint(0, vocab, (batch, seq - 3))   # only last tokens are scored

    # Student identical to teacher -> KL should be ~0.
    loss, kl, ce, n = kd_loss(teacher.clone(), teacher, labels, alpha=0.5, temperature=2.0, chunk=16)
    assert n == int((labels[:, 1:] != -100).sum())
    assert kl < 1e-4

    # A different student -> positive KL.
    student = teacher + torch.randn_like(teacher)
    _, kl2, _, _ = kd_loss(student, teacher, labels, alpha=0.5, temperature=2.0, chunk=16)
    assert kl2 > kl

    # All-masked labels -> zero contribution, no crash.
    _, _, _, n0 = kd_loss(teacher.clone(), teacher, torch.full_like(labels, -100),
                          alpha=0.5, temperature=2.0, chunk=16)
    assert n0 == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("all tests passed")
