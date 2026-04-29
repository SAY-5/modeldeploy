# modeldeploy

End-to-end ML model deployment platform. FastAPI prediction server,
versioned model registry, canary rollouts with automatic promotion
+ rollback on metric thresholds. PyTorch-shaped but model-class
agnostic — the `Model` protocol is just `__call__(features) ->
prediction`.

```
client ──HTTP──▶ Server ──Router──▶ ModelV1 (90%)
                                ╲──▶ ModelV2 (10%)  ← canary
                       │
                       └─▶ MetricsTracker → auto-promote / auto-rollback
```

## Versions

| Version | Capability | Status |
|---|---|---|
| v1 | Model registry + FastAPI prediction server + Docker image | shipped |
| v2 | SSE streaming of metric tail + per-version traffic share | shipped |
| v3 | Canary rollout with automatic promotion + rollback on error-rate breach | shipped |

## Quickstart

```bash
pip install -e ".[dev]"
pytest
modeldeploy serve
```
