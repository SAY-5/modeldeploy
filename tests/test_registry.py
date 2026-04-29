"""v1 tests: registry CRUD, active/canary semantics."""

from __future__ import annotations

import pytest

from modeldeploy import ModelRegistry, StubModel


def test_first_register_becomes_active() -> None:
    r = ModelRegistry()
    r.register("m", "v1", StubModel("m", "v1"))
    assert r.active("m").version == "v1"


def test_set_active_promotes_and_clears_canary() -> None:
    r = ModelRegistry()
    r.register("m", "v1", StubModel("m", "v1"))
    r.register("m", "v2", StubModel("m", "v2"))
    r.set_canary("m", "v2")
    assert r.canary("m").version == "v2"
    r.set_active("m", "v2")
    assert r.active("m").version == "v2"
    assert r.canary("m") is None


def test_canary_must_differ_from_active() -> None:
    r = ModelRegistry()
    r.register("m", "v1", StubModel("m", "v1"))
    with pytest.raises(ValueError):
        r.set_canary("m", "v1")


def test_versions_lists_sorted() -> None:
    r = ModelRegistry()
    r.register("m", "v3", StubModel("m", "v3"))
    r.register("m", "v1", StubModel("m", "v1"))
    r.register("m", "v2", StubModel("m", "v2"))
    assert r.versions("m") == ["v1", "v2", "v3"]


def test_set_active_unknown_version_raises() -> None:
    r = ModelRegistry()
    r.register("m", "v1", StubModel("m", "v1"))
    with pytest.raises(KeyError):
        r.set_active("m", "v99")
