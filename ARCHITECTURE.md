# Architecture

## Layers

```
┌─────────────────────────────────────────────┐
│ FastAPI: /predict, /promote, /canary, /status│
├─────────────────────────────────────────────┤
│ CanaryRouter — splits traffic by share %    │
│ MetricsTracker — per-version requests/errors │
│ RolloutPolicy — auto promote / rollback     │
├─────────────────────────────────────────────┤
│ ModelRegistry — versioned models, active +  │
│                 canary pointers per name    │
├─────────────────────────────────────────────┤
│ Model protocol — `__call__(features) -> dict`│
│   StubModel for tests; production wraps     │
│   PyTorch / ONNX / Triton                   │
└─────────────────────────────────────────────┘
```

## Why a Model protocol, not torch directly

PyTorch models are heavy to load and slow to import. Pinning the
prediction server to torch means tests need torch, CI needs torch,
and a model-class change forces a server restart.

The `Model` protocol is just `__call__(features) -> dict`. Production
wraps a torch module with:

```python
class TorchModel:
    def __init__(self, mod, version: str):
        self.mod = mod.eval()
        self.version = version
    @property
    def name(self) -> str: ...
    def __call__(self, features: dict) -> dict:
        with torch.no_grad():
            x = self._encode(features)
            y = self.mod(x)
            return {"score": float(y), "version": self.version}
```

Tests use `StubModel`. CI doesn't need torch wheels.

## Canary policy (v3)

Decision rule on each metric update:

```
delta = canary.error_rate - active.error_rate
if canary.requests < min_samples:        do nothing
elif delta > rollback_threshold:         clear canary  (rollback)
elif delta <= promote_threshold:         set_active(canary)  (promote)
else:                                    keep splitting
```

Defaults: `canary_share=10%`, `min_samples=100`,
`promote_threshold=+0.5%`, `rollback_threshold=+5%`.

The thresholds are asymmetric: a canary that's slightly *worse*
(within 0.5%) still promotes — the assumption is that a fresh model
might be marginally less stable but the team wants forward progress.
A canary that's *much* worse (>5%) rolls back. Tune to your risk
tolerance.

We don't decide a/b on response *quality* — that's a downstream
concern needing labeled ground truth. Error rate is the universal
"is this thing healthy?" signal that doesn't need labels.

## Why a versioned registry

Production model swaps that aren't versioned are the #1 source of
"the model went bad on Tuesday and we don't know what changed." The
registry pins every version; promotion sets a pointer; rollback
flips the pointer back. Audit logs follow the pointer history.

## Kubernetes (v3)

`k8s/deployment.yaml` is a reference: 3 replicas, readiness probe
on `/status/ranker`, modest resource bounds. The traffic split is
*inside* the pod — not via a service mesh — so the canary share is
deterministic per-instance rather than per-pod.

For higher-blast-radius rollouts, layer Argo Rollouts or Flagger
in front; the canary signals from this app feed straight into
their analysis steps.
