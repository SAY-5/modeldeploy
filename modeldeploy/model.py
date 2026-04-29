"""Model protocol + a deterministic stub for tests.

The protocol is `__call__(features: dict) -> dict`. Production wraps
PyTorch / ONNX / TF-Serving with a thin adapter that satisfies this.
We deliberately don't import torch at the module level so the test
surface stays light (CI doesn't need to build torch wheels).
"""

from __future__ import annotations

from typing import Protocol


class Model(Protocol):
    @property
    def name(self) -> str: ...
    def __call__(self, features: dict) -> dict: ...


class StubModel:
    """Deterministic stub. Returns `{'score': sum(features.values())}`
    plus a per-version offset so tests can verify routing.

    Optionally fails on inputs containing the key `bad` so canary
    error-rate tests can drive the auto-rollback path.
    """

    def __init__(self, name: str, version: str, offset: float = 0.0):
        self._name = name
        self.version = version
        self.offset = offset

    @property
    def name(self) -> str:
        return self._name

    def __call__(self, features: dict) -> dict:
        if "bad" in features:
            raise RuntimeError(f"{self._name}@{self.version}: bad input")
        score = self.offset + sum(float(v) for v in features.values() if isinstance(v, int | float))
        return {"score": score, "version": self.version}
