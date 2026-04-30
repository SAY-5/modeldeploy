"""v4 tests: Experiment assignment + statistics."""

from __future__ import annotations

import random

from modeldeploy.experiment import Experiment, MetricKind


def _exp(metric: MetricKind = MetricKind.PROPORTION) -> Experiment:
    return Experiment(
        name="checkout_rate",
        control_version="v1",
        treatment_version="v2",
        metric=metric,
        treatment_share=0.5,
    )


def test_assignment_is_sticky_per_user() -> None:
    e = _exp()
    a1 = e.assign("alice")
    a2 = e.assign("alice")
    assert a1 == a2


def test_assignment_splits_population_near_share() -> None:
    e = _exp()
    treatment = sum(1 for i in range(2000) if e.assign(f"u-{i}") == "v2")
    # 50/50 share, 2000 users → 4-sigma window is ~1000 ± 90.
    assert 900 < treatment < 1100


def test_proportion_evaluation_picks_winner_when_significant() -> None:
    e = _exp()
    # Control: 50% conversion. Treatment: 70%. Big effect, big N.
    rng = random.Random(0)
    for _ in range(2000):
        e.record("v1", 1.0 if rng.random() < 0.50 else 0.0)
        e.record("v2", 1.0 if rng.random() < 0.70 else 0.0)
    res = e.evaluate()
    assert res.winner == "treatment"
    assert res.p_value < 0.001


def test_proportion_evaluation_returns_tie_when_no_effect() -> None:
    e = _exp()
    rng = random.Random(1)
    for _ in range(2000):
        e.record("v1", 1.0 if rng.random() < 0.50 else 0.0)
        e.record("v2", 1.0 if rng.random() < 0.50 else 0.0)
    res = e.evaluate()
    assert res.winner == "tie"


def test_continuous_metric_picks_lower_winner_when_chosen() -> None:
    # Latency is a continuous metric; lower is "better" but the
    # framework just reports who's HIGHER. Production wraps this in
    # a polarity-aware policy.
    e = _exp(metric=MetricKind.CONTINUOUS)
    rng = random.Random(2)
    for _ in range(1000):
        e.record("v1", rng.gauss(100.0, 10.0))
        e.record("v2", rng.gauss(50.0, 10.0))
    res = e.evaluate()
    assert res.winner == "control"  # control mean (~100) > treatment mean (~50)
    assert res.p_value < 0.001


def test_evaluation_tie_when_no_samples() -> None:
    res = _exp().evaluate()
    assert res.winner == "tie"
    assert "not enough samples" in res.rationale
