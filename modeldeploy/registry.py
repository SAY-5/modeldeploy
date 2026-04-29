"""Model registry. Tracks per-name versions and exposes "the active
version" + "the canary version" so the prediction server knows what
to route to.

The registry is in-process. Production drops in a Postgres adapter
(or S3-backed metadata) — the contract is `register(name, version,
model)` + `active(name)` + `canary(name)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from modeldeploy.model import Model


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    name: str
    version: str
    model: Model


@dataclass
class ModelRegistry:
    _models: dict[tuple[str, str], RegisteredModel] = field(default_factory=dict)
    _active: dict[str, str] = field(default_factory=dict)
    _canary: dict[str, str] = field(default_factory=dict)

    def register(self, name: str, version: str, model: Model) -> None:
        self._models[(name, version)] = RegisteredModel(name, version, model)
        # First-registered version becomes active.
        self._active.setdefault(name, version)

    def get(self, name: str, version: str) -> RegisteredModel | None:
        return self._models.get((name, version))

    def versions(self, name: str) -> list[str]:
        return sorted(v for (n, v) in self._models if n == name)

    def set_active(self, name: str, version: str) -> None:
        if (name, version) not in self._models:
            raise KeyError(f"{name}@{version} not registered")
        self._active[name] = version
        # Promoting active clears any canary for that name.
        self._canary.pop(name, None)

    def set_canary(self, name: str, version: str) -> None:
        if (name, version) not in self._models:
            raise KeyError(f"{name}@{version} not registered")
        if version == self._active.get(name):
            raise ValueError("canary version must differ from active")
        self._canary[name] = version

    def clear_canary(self, name: str) -> None:
        self._canary.pop(name, None)

    def active(self, name: str) -> RegisteredModel | None:
        v = self._active.get(name)
        return self.get(name, v) if v else None

    def canary(self, name: str) -> RegisteredModel | None:
        v = self._canary.get(name)
        return self.get(name, v) if v else None
