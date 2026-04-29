"""FastAPI prediction server.

Endpoints:
    POST   /predict/{name}                — route request through canary
    POST   /models/{name}/{version}/promote — manual promote canary
    POST   /models/{name}/{version}/canary  — set canary
    DELETE /models/{name}/canary           — clear canary
    GET    /status/{name}                  — canary + active metrics
    GET    /metrics/stream                 — SSE feed of metric tail (v2)
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from modeldeploy.canary import CanaryRouter, RolloutPolicy
from modeldeploy.metrics import MetricsTracker
from modeldeploy.registry import ModelRegistry


def create_app(
    registry: ModelRegistry | None = None,
    metrics: MetricsTracker | None = None,
    policy: RolloutPolicy | None = None,
) -> FastAPI:
    reg = registry or ModelRegistry()
    mt = metrics or MetricsTracker()
    router = CanaryRouter(reg, mt, policy or RolloutPolicy())

    app = FastAPI(title="modeldeploy")

    @app.post("/predict/{name}")
    def predict(name: str, features: dict[str, Any]) -> dict:
        rm = router.route(name)
        if rm is None:
            raise HTTPException(404, f"no model {name}")
        try:
            out = rm.model(features)
        except Exception as e:
            router.record(name, rm.version, error=True)
            raise HTTPException(500, str(e)) from e
        router.record(name, rm.version, error=False)
        out.setdefault("served_by", rm.version)
        return out

    @app.post("/models/{name}/{version}/promote")
    def promote(name: str, version: str) -> dict:
        try:
            reg.set_active(name, version)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        return {"name": name, "active": version}

    @app.post("/models/{name}/{version}/canary")
    def set_canary(name: str, version: str) -> dict:
        try:
            reg.set_canary(name, version)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e
        return {"name": name, "canary": version}

    @app.delete("/models/{name}/canary")
    def clear_canary(name: str) -> dict:
        reg.clear_canary(name)
        return {"name": name, "canary": None}

    @app.get("/status/{name}")
    def status(name: str) -> dict:
        return router.status(name)

    @app.get("/metrics/stream")
    def stream() -> StreamingResponse:
        async def gen():
            yield 'event: start\ndata: {"ok":true}\n\n'
            for _ in range(3):
                snap = mt.all()
                payload = [
                    {
                        "name": m.name,
                        "version": m.version,
                        "requests": m.requests,
                        "errors": m.errors,
                        "error_rate": m.error_rate,
                    }
                    for m in snap
                ]
                yield f"event: metrics\ndata: {json.dumps(payload)}\n\n"
                await asyncio.sleep(0)
            yield 'event: done\ndata: {"ok":true}\n\n'

        return StreamingResponse(gen(), media_type="text/event-stream")

    # Expose internals for tests.
    app.state.registry = reg
    app.state.metrics = mt
    app.state.router = router
    return app
