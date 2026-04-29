"""v3: canary rollout router + auto-promotion / rollback policy.

The router splits traffic between the active and canary versions per
a configured share (e.g., 10% to canary). After a configurable
minimum sample size, the policy decides:

- If the canary's error rate is *worse* than the active's by more
  than `rollback_threshold`, clear the canary (rollback).
- If the canary's error rate is *no worse* than the active's by more
  than `promote_threshold` and the canary has handled at least
  `min_samples` requests, promote the canary to active.
- Otherwise keep splitting.

We don't decide a/b on response *quality* — that's a downstream
concern that needs labeled ground truth. Error rate is a universal
"is this thing healthy?" signal that doesn't need labels.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from modeldeploy.metrics import MetricsTracker, ModelMetrics
from modeldeploy.registry import ModelRegistry


@dataclass(frozen=True, slots=True)
class RolloutPolicy:
    canary_share: float = 0.1  # 10% to canary by default
    min_samples: int = 100  # sample floor before any decision
    promote_threshold: float = 0.005  # canary may be 0.5% worse and still promote
    rollback_threshold: float = 0.05  # canary >5% worse → rollback


@dataclass
class CanaryRouter:
    registry: ModelRegistry
    metrics: MetricsTracker
    policy: RolloutPolicy = RolloutPolicy()
    rng: random.Random = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.rng is None:
            self.rng = random.Random()

    def route(self, name: str):
        """Pick a model for this request: canary with probability
        `canary_share` if a canary exists, else active. Returns the
        `RegisteredModel` (or None if nothing's registered)."""
        active = self.registry.active(name)
        canary = self.registry.canary(name)
        if canary is None:
            return active
        return canary if self.rng.random() < self.policy.canary_share else active

    def record(self, name: str, version: str, *, error: bool) -> None:
        self.metrics.record(name, version, error=error)
        self._evaluate_policy(name)

    def _evaluate_policy(self, name: str) -> None:
        active = self.registry.active(name)
        canary = self.registry.canary(name)
        if active is None or canary is None:
            return
        a_m = self.metrics.snapshot(name, active.version)
        c_m = self.metrics.snapshot(name, canary.version)
        if c_m.requests < self.policy.min_samples:
            return
        delta = c_m.error_rate - a_m.error_rate
        if delta > self.policy.rollback_threshold:
            self.registry.clear_canary(name)
            return
        if delta <= self.policy.promote_threshold:
            self.registry.set_active(name, canary.version)

    def status(self, name: str) -> dict:
        active = self.registry.active(name)
        canary = self.registry.canary(name)
        out: dict = {"name": name}
        if active:
            out["active"] = _metrics_dict(self.metrics.snapshot(name, active.version))
        if canary:
            out["canary"] = _metrics_dict(self.metrics.snapshot(name, canary.version))
            out["canary_share"] = self.policy.canary_share
        return out


def _metrics_dict(m: ModelMetrics) -> dict:
    return {
        "version": m.version,
        "requests": m.requests,
        "errors": m.errors,
        "error_rate": m.error_rate,
    }
