"""v3 tests: canary router auto-promotion + auto-rollback."""

from __future__ import annotations

import random

from modeldeploy import (
    CanaryRouter,
    MetricsTracker,
    ModelRegistry,
    RolloutPolicy,
    StubModel,
)


def _setup(canary_share: float = 0.1) -> CanaryRouter:
    reg = ModelRegistry()
    reg.register("m", "v1", StubModel("m", "v1"))
    reg.register("m", "v2", StubModel("m", "v2"))
    reg.set_canary("m", "v2")
    return CanaryRouter(
        reg,
        MetricsTracker(),
        RolloutPolicy(canary_share=canary_share, min_samples=10, rollback_threshold=0.1),
        rng=random.Random(42),
    )


def test_routing_sends_some_traffic_to_canary() -> None:
    router = _setup(canary_share=0.5)
    seen = {"v1": 0, "v2": 0}
    for _ in range(200):
        rm = router.route("m")
        seen[rm.version] += 1
    # 50/50 split: each should be in [60, 140] (3-sigma).
    assert 60 < seen["v1"] < 140
    assert 60 < seen["v2"] < 140


def test_no_canary_routes_active_only() -> None:
    reg = ModelRegistry()
    reg.register("m", "v1", StubModel("m", "v1"))
    router = CanaryRouter(reg, MetricsTracker())
    for _ in range(20):
        assert router.route("m").version == "v1"


def test_auto_promote_when_canary_is_healthy() -> None:
    router = _setup()
    # Both versions error-free across enough samples.
    for _ in range(50):
        router.record("m", "v1", error=False)
    for _ in range(50):
        router.record("m", "v2", error=False)
    # Canary should have been promoted.
    assert router.registry.active("m").version == "v2"
    assert router.registry.canary("m") is None


def test_auto_rollback_when_canary_errors() -> None:
    router = _setup()
    # v1 healthy.
    for _ in range(100):
        router.record("m", "v1", error=False)
    # v2 errors heavily — 100% error rate.
    for _ in range(50):
        router.record("m", "v2", error=True)
    # Canary cleared.
    assert router.registry.canary("m") is None
    # Active stayed v1.
    assert router.registry.active("m").version == "v1"


def test_holds_pattern_below_min_samples() -> None:
    router = _setup()
    # Below min_samples: neither promote nor rollback.
    for _ in range(5):
        router.record("m", "v2", error=False)
    assert router.registry.active("m").version == "v1"
    assert router.registry.canary("m").version == "v2"
