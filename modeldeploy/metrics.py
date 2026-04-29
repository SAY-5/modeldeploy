"""Per-version metrics tracker. Counts request totals + errors and
exposes derived rates that the canary policy reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    name: str
    version: str
    requests: int
    errors: int

    @property
    def error_rate(self) -> float:
        if self.requests == 0:
            return 0.0
        return self.errors / self.requests


@dataclass
class _Counts:
    requests: int = 0
    errors: int = 0


class MetricsTracker:
    def __init__(self) -> None:
        self._lock = Lock()
        self._c: dict[tuple[str, str], _Counts] = {}

    def record(self, name: str, version: str, *, error: bool) -> None:
        with self._lock:
            c = self._c.setdefault((name, version), _Counts())
            c.requests += 1
            if error:
                c.errors += 1

    def snapshot(self, name: str, version: str) -> ModelMetrics:
        with self._lock:
            c = self._c.get((name, version), _Counts())
            return ModelMetrics(name=name, version=version, requests=c.requests, errors=c.errors)

    def all(self) -> list[ModelMetrics]:
        with self._lock:
            return [
                ModelMetrics(name=n, version=v, requests=c.requests, errors=c.errors)
                for (n, v), c in self._c.items()
            ]
