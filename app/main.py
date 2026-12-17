"""FastAPI serving layer: prediction, drift assessment, and metrics.

Run locally::

    uvicorn app.main:app --reload

If the registry has no production model yet, a demo model is trained on
seeded synthetic data at startup so the API works out of the box. Set
``MLOPS_REGISTRY_DIR`` to point at a different registry directory.
"""

from __future__ import annotations

import os
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.data import FEATURES, validate_dataframe
from app.drift import assess_drift
from app.monitoring import MetricsCollector
from app.registry import LocalModelRegistry, RegistryError
from app.training import predict_probabilities, train_and_register


class PredictRequest(BaseModel):
    age: float = Field(ge=18, le=90)
    annual_income: float = Field(ge=10_000, le=300_000)
    credit_utilization: float = Field(ge=0.0, le=1.0)
    num_open_accounts: float = Field(ge=0, le=30)
    tenure_months: float = Field(ge=0, le=360)
    transaction_count_30d: float = Field(ge=0, le=500)
    avg_transaction_amount: float = Field(ge=0.0, le=5_000.0)
    late_payments_12m: float = Field(ge=0, le=12)


class DriftRequest(BaseModel):
    records: list[PredictRequest] = Field(min_length=20)


class ModelService:
    """Holds the production model + reference data, reloadable on promote."""

    def __init__(self, registry: LocalModelRegistry, bootstrap: bool = True):
        self.registry = registry
        self.model = None
        self.metadata: dict = {}
        self.reference: pd.DataFrame | None = None
        self.reference_predictions = None
        try:
            self.reload()
        except RegistryError:
            if bootstrap:
                train_and_register(registry, promote=True, experiment_log=None)
                self.reload()

    def reload(self) -> None:
        (
            self.model,
            self.metadata,
            self.reference,
            self.reference_predictions,
        ) = self.registry.load_production()

    @property
    def version(self) -> int | None:
        return self.metadata.get("version")


def create_app(registry_dir: str | None = None, bootstrap: bool = True) -> FastAPI:
    registry = LocalModelRegistry(
        registry_dir or os.environ.get("MLOPS_REGISTRY_DIR", "artifacts/registry")
    )
    service = ModelService(registry, bootstrap=bootstrap)
    metrics = MetricsCollector()

    app = FastAPI(
        title="MLOps Drift Monitoring (synthetic-data portfolio demo)",
        version="0.1.0",
    )
    app.state.service = service
    app.state.metrics = metrics

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        metrics.record_request(
            request.url.path, response.status_code, time.perf_counter() - start
        )
        return response

    def require_model() -> None:
        if service.model is None:
            raise HTTPException(status_code=503, detail="no production model registered")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model_loaded": service.model is not None,
            "production_version": service.version,
        }

    @app.get("/model")
    def model_info() -> dict:
        require_model()
        return {
            "version": service.version,
            "stage": "production",
            "params": service.metadata.get("params", {}),
            "metrics": service.metadata.get("metrics", {}),
            "data_hash": service.metadata.get("data_hash"),
            "registered_at": service.metadata.get("registered_at"),
        }

    @app.post("/predict")
    def predict(payload: PredictRequest) -> dict:
        require_model()
        row = pd.DataFrame([{f: getattr(payload, f) for f in FEATURES}])
        probability = float(predict_probabilities(service.model, row)[0])
        label = int(probability >= 0.5)
        metrics.record_prediction(label)
        return {
            "prediction": label,
            "probability": round(probability, 4),
            "model_version": service.version,
        }

    @app.post("/drift")
    def drift(payload: DriftRequest) -> dict:
        require_model()
        current = pd.DataFrame([r.model_dump() for r in payload.records])[FEATURES]
        report = validate_dataframe(current)
        if not report.passed:
            raise HTTPException(status_code=422, detail=report.errors)
        current_predictions = predict_probabilities(service.model, current)
        result = assess_drift(
            service.reference,
            current,
            reference_predictions=service.reference_predictions,
            current_predictions=current_predictions,
        )
        metrics.record_drift_check(result["trigger_retraining"])
        return {"model_version": service.version, **result}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        return metrics.render_prometheus()

    return app


app = create_app()
