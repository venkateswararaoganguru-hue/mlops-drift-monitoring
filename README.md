# MLOps Drift Monitoring

A compact, runnable model-lifecycle system: schema-validated training,
experiment-run recording, a versioned model registry with production
promotion, PSI/KS data + prediction drift detection with a
retraining-trigger decision, and FastAPI serving with Prometheus-style
metrics.

> **Honest scope:** this is a portfolio implementation built to
> demonstrate MLOps patterns. All data is **synthetic** (generated
> locally, seeded) — no employer code, data, or metrics are used. The
> model registry is a local file-based stand-in for a managed registry;
> MLflow / Azure ML / AKS / Prometheus / Grafana / Airflow appear only
> in the production scale-out design at the bottom, not as implemented
> integrations.

## Why this exists

Models degrade silently when the population they score drifts away from
the population they were trained on. A production ML system therefore
needs more than a trained model — it needs:

1. **Validated inputs** — bad batches fail loudly with a clear report.
2. **Reproducible training** — every run records params, metrics, and a
   hash of the training data.
3. **A registry** — versions are registered, promoted to production,
   and archived, never overwritten.
4. **Drift monitoring** — feature and prediction distributions are
   compared against the training reference, with thresholds that turn
   "something changed" into an explicit retraining decision.
5. **Operational metrics** — request, prediction, drift-check, and
   latency counters a monitoring stack can scrape.

This repo implements each of those locally, end to end, with tests.

## Architecture / lifecycle

```mermaid
flowchart LR
    A[Synthetic data<br/>seeded generator] --> B[Schema validation<br/>columns / types / ranges / missing rate]
    B --> C[Training pipeline<br/>scaler + logistic regression]
    C --> D[Experiment log<br/>params, metrics, data hash]
    C --> E[Local model registry<br/>versioned, staging → production]
    E --> F[FastAPI serving<br/>/predict /model /health]
    E --> G[Reference distribution<br/>features + predictions]
    H[New batch] --> I[Drift assessment<br/>PSI + KS per feature, prediction PSI]
    G --> I
    I --> J{Trigger<br/>retraining?}
    J -- yes, with reasons --> C
    J -- no --> K[Keep serving]
    F --> L[/metrics<br/>Prometheus text format]
    I --> L
```

## What's implemented

| Area | Implementation |
|---|---|
| Data | Seeded synthetic credit-risk-style dataset (8 numeric features, binary target); a `shifted=True` variant simulates population drift |
| Validation | Required columns, numeric types, per-column missing-rate limit (5%), value ranges, 0/1 target — every failure listed in a report |
| Training | Stratified split, `StandardScaler` + logistic regression (scikit-learn), seeded; accuracy / F1 / PR-AUC recorded |
| Experiment tracking | JSONL run log + registry metadata: params, metrics, SHA-256 data hash, row counts, timestamp |
| Model registry | Local file-based: `registry.json` index, per-version model + metadata + reference data; register → promote → archive previous production |
| Drift detection | PSI (reference-quantile bins) and two-sample KS statistic implemented with numpy; per-feature status, prediction drift, configurable thresholds |
| Retraining trigger | Fires on any PSI/KS alert or ≥2 warning features; always returns human-readable reasons |
| Serving | FastAPI: `GET /health`, `GET /model`, `POST /predict`, `POST /drift`, `GET /metrics` |
| Monitoring | In-process counters (requests by endpoint/status, predictions by label, drift checks, triggers) + latency summary, rendered as Prometheus text |
| CLI | `train`, `status`, `promote`, `simulate-drift` |
| Tests | 19 pytest tests: validation, PSI/KS behavior, registry versioning/promotion, trigger on/off, API endpoints |

## Quickstart

```bash
git clone https://github.com/venkateswararaoganguru-hue/mlops-drift-monitoring.git
cd mlops-drift-monitoring
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # runtime + pytest/httpx

python -m pytest -q            # 19 passed
```

### Train, register, promote

```bash
python -m app.cli train --n 4000 --seed 42 --promote
python -m app.cli status
```

Actual output of that command (metrics only; the full run record also
includes params, timestamp, and data hash
`580216256ff4aab13d570d1534027790ac7c7f3e1eacc4077f0afe72a4de167e`):

```json
"metrics": {
  "accuracy": 0.861,
  "f1": 0.3767,
  "pr_auc": 0.5439,
  "positive_rate_test": 0.16
}
```

PR-AUC of 0.544 against a 0.16 positive rate (the no-skill PR-AUC
baseline) shows real signal on intentionally noisy synthetic labels;
F1 at the default 0.5 threshold is modest because the classes are
imbalanced — exactly the kind of trade-off the recorded metrics make
visible before promotion.

### Simulate drift and get a retraining decision

```bash
python -m app.cli simulate-drift --shifted   --n 1000 --seed 7
python -m app.cli simulate-drift --no-shift  --n 1000 --seed 123
```

Shifted batch (lower income, higher credit utilization, more late
payments) — actual result:

```json
"drifted_features": ["age", "annual_income", "credit_utilization",
                     "transaction_count_30d", "late_payments_12m"],
"feature_psi": {
  "age": 0.2028, "annual_income": 0.2125, "credit_utilization": 1.3369,
  "num_open_accounts": 0.0092, "tenure_months": 0.0074,
  "transaction_count_30d": 0.4411, "avg_transaction_amount": 0.0352,
  "late_payments_12m": 0.6933
},
"prediction_drift": {"psi": 1.7297, "status": "alert",
                     "reference_mean_probability": 0.1622,
                     "current_mean_probability": 0.4813},
"trigger_retraining": true
```
```
Decision: RETRAIN
```

Same-distribution batch — actual result: no drifted features,
prediction PSI 0.012 (stable), `trigger_retraining: false`,
`Decision: no retraining needed`. The trigger distinguishes real shift
from sampling noise instead of firing on every batch.

### Serve the API

```bash
uvicorn app.main:app --reload   # bootstraps a demo model if registry is empty
```

```bash
curl localhost:8000/health
# {"status":"ok","model_loaded":true,"production_version":1}

curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "age": 44, "annual_income": 85000, "credit_utilization": 0.35,
  "num_open_accounts": 6, "tenure_months": 72,
  "transaction_count_30d": 55, "avg_transaction_amount": 80.0,
  "late_payments_12m": 1}'
# {"prediction":0,"probability":0.1134,"model_version":1}

curl localhost:8000/model     # production version, params, metrics, data hash
curl localhost:8000/metrics   # Prometheus text exposition
```

`POST /drift` accepts `{"records": [ ...at least 20 feature objects... ]}`
and returns the full per-feature PSI/KS report plus the trigger
decision. Out-of-schema records are rejected with HTTP 422.

### Docker

```bash
docker build -t mlops-drift-monitoring .
docker run -p 8000:8000 mlops-drift-monitoring
```

## Drift thresholds — how to read them

| Signal | Stable | Warning | Alert |
|---|---|---|---|
| PSI per feature / predictions | < 0.10 | 0.10 – 0.25 | ≥ 0.25 |
| KS statistic per feature | — | — | ≥ 0.20 |

Retraining triggers when any feature or the predictions hit alert
level, or when two or more features are at warning level. Thresholds
live in `DriftThresholds` (`app/drift.py`) and are reported back in
every drift response, so a decision can always be traced to the exact
limits that produced it. These are conventional starting points, not
universal constants — in production they should be tuned against
observed batch-to-batch variance and the cost of retraining vs. the
cost of serving a stale model.

## Repository layout

```
app/
  data.py        synthetic generator + schema validation
  training.py    training pipeline + experiment-run recording
  registry.py    local versioned model registry (register/promote/load)
  drift.py       PSI, KS, drift report, retraining trigger
  monitoring.py  counters + latency, Prometheus text rendering
  main.py        FastAPI app (/health /model /predict /drift /metrics)
  cli.py         train / status / promote / simulate-drift
tests/           validation, drift, registry/training, API tests
Dockerfile       slim Python image serving the API on :8000
artifacts/       generated at runtime (gitignored): registry + run log
```

## Production scale-out (design, not implemented here)

How each local piece maps to a managed production stack:

- **Experiment tracking & registry** → MLflow Tracking + Model Registry,
  or Azure ML registered models with stage transitions and approval
  gates. The local registry deliberately mirrors that interface
  (version, stage, metadata, production pointer).
- **Training pipeline** → scheduled/triggered pipeline (e.g. Azure ML
  pipelines or Airflow) that runs validation → training → evaluation
  gates → registration; the drift trigger becomes the pipeline trigger
  instead of a CLI printout.
- **Serving** → container on Kubernetes (e.g. AKS) behind an ingress,
  with the production model version pinned per deployment and
  blue/green or canary rollout on promotion.
- **Monitoring** → Prometheus scraping `/metrics` (the exposition format
  here is already compatible), Grafana dashboards/alerts on prediction
  mix, drift-trigger rate, and latency; scheduled batch drift jobs
  scoring recent production traffic against the reference distribution.
- **Data validation** → contract tests in CI plus a feature-store /
  data-quality layer (e.g. Great Expectations) at ingestion.
- **Artifacts** → object storage with signed, checksummed model files
  instead of local pickle (pickle is only safe for artifacts you
  produced yourself — a real deployment should prefer a safer format
  such as ONNX).

## Limitations

- Synthetic data with a known generating process; metrics demonstrate
  the pipeline, not real-world model quality.
- Single-node, in-memory metrics (reset on restart); no auth on the API.
- Drift is assessed on demand / by CLI, not on a schedule, and the
  retraining trigger produces a decision — it does not retrain by
  itself.
- Local pickle artifacts and a file registry are demo-grade storage.

## Author

Venkateswararao Ganguru — Senior AI/ML Engineer.
More projects: https://github.com/venkateswararaoganguru-hue
