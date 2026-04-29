"""v1 + v2 tests: FastAPI prediction endpoint + SSE metric stream."""

from __future__ import annotations

from fastapi.testclient import TestClient

from modeldeploy import ModelRegistry, StubModel, create_app


def _client_with_model() -> TestClient:
    reg = ModelRegistry()
    reg.register("ranker", "v1", StubModel("ranker", "v1", offset=10.0))
    return TestClient(create_app(registry=reg))


def test_predict_returns_model_output() -> None:
    c = _client_with_model()
    r = c.post("/predict/ranker", json={"a": 1, "b": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["score"] == 13.0  # 10 + 1 + 2
    assert body["served_by"] == "v1"


def test_predict_unknown_model_returns_404() -> None:
    c = _client_with_model()
    r = c.post("/predict/missing", json={})
    assert r.status_code == 404


def test_predict_failure_returns_500_and_records_error() -> None:
    c = _client_with_model()
    r = c.post("/predict/ranker", json={"bad": 1})
    assert r.status_code == 500
    # Model recorded an error.
    status = c.get("/status/ranker").json()
    assert status["active"]["errors"] == 1


def test_metrics_stream_emits_sse_frames() -> None:
    c = _client_with_model()
    c.post("/predict/ranker", json={"x": 1})
    with c.stream("GET", "/metrics/stream") as resp:
        body = b"".join(resp.iter_bytes()).decode()
    assert "event: start\n" in body
    assert "event: metrics\n" in body
    assert "event: done\n" in body


def test_canary_endpoint_sets_and_clears() -> None:
    reg = ModelRegistry()
    reg.register("m", "v1", StubModel("m", "v1"))
    reg.register("m", "v2", StubModel("m", "v2"))
    c = TestClient(create_app(registry=reg))
    r = c.post("/models/m/v2/canary")
    assert r.status_code == 200
    r = c.delete("/models/m/canary")
    assert r.status_code == 200
