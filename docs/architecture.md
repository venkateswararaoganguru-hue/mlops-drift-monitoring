# Architecture

A compact model-lifecycle system as a portfolio implementation on
**synthetic, seeded data**. The registry is a local file-based
stand-in for a managed registry; MLflow / Azure ML / AKS / Prometheus
/ Grafana / Airflow appear only in the README's production scale-out
design, not as implemented integrations.

## Lifecycle flow

```text
generate_synthetic ─► validate_dataframe ─► train_model
   (seeded; shifted      (columns, types,     (scaler + logistic
    variant = drift)      missing rate,        regression, seeded)
                          ranges, target)          │
                                    ┌──────────────┼───────────────┐
                                    ▼              ▼               ▼
                            experiment log   LocalModelRegistry   reference
                            (params,         (versioned; register  distribution
                             metrics,         → promote → archive  (features +
                             data hash)       previous production) predictions)
                                                   │
                              ┌────────────────────┴───────────────────┐
                              ▼                                        ▼
                    FastAPI serving                          drift assessment
                    /health /model /predict                  PSI + KS per feature,
                    /drift /metrics                          prediction PSI,
                                                             retraining decision
                                                             with reasons
```

## Components

| Module | Responsibility |
|---|---|
| `app/data.py` | Seeded synthetic credit-risk-style data (8 numeric features, binary target), a `shifted=True` drift variant, and schema validation returning a full failure report. |
| `app/training.py` | Stratified split, scaler + logistic regression, accuracy/F1/PR-AUC, SHA-256 data hash, run recording, `train_and_register`. |
| `app/registry.py` | `LocalModelRegistry`: `registry.json` index, per-version model/metadata/reference data, register → promote → archive; versions are never overwritten. |
| `app/drift.py` | PSI on reference-quantile bins and two-sample KS implemented with numpy, per-feature status, prediction drift, configurable `DriftThresholds`, retraining trigger with human-readable reasons. |
| `app/monitoring.py` | `MetricsCollector`: request/prediction/drift counters and latency summary rendered as Prometheus text. |
| `app/main.py` | `create_app()` FastAPI service; bootstraps a demo model if the registry is empty. |
| `app/cli.py` | `train`, `status`, `promote`, `simulate-drift` commands. |

## Design decisions

- **Validation fails loudly and completely.** Every schema failure is
  listed in one report instead of raising on the first problem, so a
  bad batch is fixable in one pass.
- **Promotion is a pointer move, not an overwrite.** The previous
  production version is archived, which makes rollback a registry
  operation rather than a retrain.
- **Drift output is a decision, not a chart.** Thresholds turn PSI/KS
  values into `trigger_retraining` plus reasons; the trigger fires on
  any alert or ≥2 warning features.
- **Reproducibility is recorded, not assumed.** Each run stores
  params, metrics, row counts, timestamp, and the training-data hash.
- **Metrics use the real exposition format.** `/metrics` emits
  Prometheus text a real scraper could consume, even though counters
  here are in-process.

## Limitations

- Synthetic data with a known generating process; metrics demonstrate
  the pipeline, not real-world model quality.
- Local pickle artifacts are demo-grade storage (only safe for
  artifacts you produced); production should use signed artifacts in
  object storage, ideally a safer format such as ONNX.
- Drift is assessed on demand/CLI, not scheduled, and the trigger
  produces a decision — it does not retrain by itself.
- In-memory metrics reset on restart; the API has no auth.
