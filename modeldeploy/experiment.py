"""v4: A/B experiment framework on top of canary routing.

Canary (v3) is "ship 10% to a new version and roll back if it
breaks". Experiments (v4) are "compare two versions on a real
metric — conversion rate, CTR, latency — and pick the winner with
statistical confidence".

A `Experiment` declares two arms (control, treatment), a per-request
assignment policy (user-id-hash for sticky assignment), and a
metric collector. After enough samples, `evaluate()` returns a
typed `ExperimentResult` with a winner + p-value (z-test on
proportions for conversion-rate, Welch's t-test on continuous
metrics).

The code path is intentionally policy-pure — no dependencies on
the rest of the deployment stack — so a separate experimentation
service (Statsig, GrowthBook, in-house) can swap in trivially.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import StrEnum


class MetricKind(StrEnum):
    PROPORTION = "proportion"  # binary outcome (converted, clicked)
    CONTINUOUS = "continuous"  # numeric outcome (latency, value)


@dataclass
class ArmStats:
    """Running tallies for one arm of the experiment."""

    n: int = 0
    # PROPORTION: count of successes
    successes: int = 0
    # CONTINUOUS: sum + sum-of-squares for online mean/variance
    sum: float = 0.0
    sum_sq: float = 0.0


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    winner: str        # "control" | "treatment" | "tie"
    p_value: float
    control_metric: float
    treatment_metric: float
    n_control: int
    n_treatment: int
    rationale: str


@dataclass
class Experiment:
    name: str
    control_version: str
    treatment_version: str
    metric: MetricKind = MetricKind.PROPORTION
    treatment_share: float = 0.5
    significance_level: float = 0.05
    control_stats: ArmStats = field(default_factory=ArmStats)
    treatment_stats: ArmStats = field(default_factory=ArmStats)

    def assign(self, user_id: str) -> str:
        """Sticky assignment: hash user_id → bucket. Same user always
        sees the same arm so within-user comparisons stay valid."""
        h = int(hashlib.blake2b(
            (self.name + ":" + user_id).encode("utf-8"),
            digest_size=8,
        ).hexdigest(), 16)
        bucket = (h % 10000) / 10000.0
        return self.treatment_version if bucket < self.treatment_share else self.control_version

    def record(self, version: str, value: float) -> None:
        if version == self.control_version:
            arm = self.control_stats
        elif version == self.treatment_version:
            arm = self.treatment_stats
        else:
            return  # Unknown version, ignore (could be a third version routed elsewhere)
        arm.n += 1
        if self.metric == MetricKind.PROPORTION:
            arm.successes += 1 if value > 0 else 0
        else:
            arm.sum += value
            arm.sum_sq += value * value

    def evaluate(self) -> ExperimentResult:
        c = self.control_stats
        t = self.treatment_stats
        if c.n == 0 or t.n == 0:
            return ExperimentResult(
                winner="tie",
                p_value=1.0,
                control_metric=0.0,
                treatment_metric=0.0,
                n_control=c.n,
                n_treatment=t.n,
                rationale="not enough samples",
            )
        if self.metric == MetricKind.PROPORTION:
            return self._eval_proportion()
        return self._eval_continuous()

    def _eval_proportion(self) -> ExperimentResult:
        c = self.control_stats
        t = self.treatment_stats
        p_c = c.successes / c.n
        p_t = t.successes / t.n
        # Pooled-variance two-proportion z-test.
        p_pool = (c.successes + t.successes) / (c.n + t.n)
        var = p_pool * (1 - p_pool) * (1.0 / c.n + 1.0 / t.n)
        z = 0.0 if var <= 0 else (p_t - p_c) / math.sqrt(var)
        p_value = 2 * (1 - _norm_cdf(abs(z)))
        return self._verdict(p_c, p_t, p_value, "proportion")

    def _eval_continuous(self) -> ExperimentResult:
        c = self.control_stats
        t = self.treatment_stats
        m_c = c.sum / c.n
        m_t = t.sum / t.n
        var_c = max(0.0, c.sum_sq / c.n - m_c * m_c)
        var_t = max(0.0, t.sum_sq / t.n - m_t * m_t)
        # Welch's t — degrees of freedom approximation skipped; we
        # use z-table since N is typically large in production.
        se = math.sqrt(var_c / c.n + var_t / t.n) if (var_c + var_t) > 0 else 0
        z = 0.0 if se <= 0 else (m_t - m_c) / se
        p_value = 2 * (1 - _norm_cdf(abs(z)))
        return self._verdict(m_c, m_t, p_value, "continuous mean")

    def _verdict(self, c_metric: float, t_metric: float, p: float, label: str) -> ExperimentResult:
        c = self.control_stats
        t = self.treatment_stats
        if p > self.significance_level:
            winner = "tie"
            why = f"{label} delta {(t_metric - c_metric):+.4f} not significant (p={p:.3f})"
        elif t_metric > c_metric:
            winner = "treatment"
            why = f"{label} {t_metric:.4f} > {c_metric:.4f}, p={p:.3f}"
        else:
            winner = "control"
            why = f"{label} {c_metric:.4f} > {t_metric:.4f}, p={p:.3f}"
        return ExperimentResult(
            winner=winner,
            p_value=p,
            control_metric=c_metric,
            treatment_metric=t_metric,
            n_control=c.n,
            n_treatment=t.n,
            rationale=why,
        )


def _norm_cdf(x: float) -> float:
    """Φ(x), the standard normal CDF. Closed-form via erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
