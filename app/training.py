"""Training pipeline with experiment-run recording.

Each run records its parameters, metrics, a hash of the training data,
and a timestamp -- the minimum needed to reproduce or audit a model
version. Records are appended to a JSONL experiment log and also stored
in the registry entry for the registered version.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.data import FEATURES, TARGET, generate_synthetic, validate_dataframe
from app.registry import LocalModelRegistry


def data_hash(df: pd.DataFrame) -> str:
    """Stable SHA-256 over the dataframe contents (order-sensitive)."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def train_model(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.25,
    C: float = 1.0,
) -> tuple[Pipeline, dict]:
    """Validate, split, train, and evaluate. Returns (model, run_record)."""
    report = validate_dataframe(df, require_target=True)
    if not report.passed:
        raise ValueError(report.summary())

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df[TARGET]
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=C, max_iter=1_000, random_state=seed)),
        ]
    )
    model.fit(train_df[FEATURES], train_df[TARGET])

    probabilities = model.predict_proba(test_df[FEATURES])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": round(float(accuracy_score(test_df[TARGET], predictions)), 4),
        "f1": round(float(f1_score(test_df[TARGET], predictions)), 4),
        "pr_auc": round(float(average_precision_score(test_df[TARGET], probabilities)), 4),
        "positive_rate_test": round(float(test_df[TARGET].mean()), 4),
    }
    run_record = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "params": {
            "model": "logistic_regression",
            "C": C,
            "seed": seed,
            "test_size": test_size,
            "features": FEATURES,
        },
        "metrics": metrics,
        "data_hash": data_hash(df),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    return model, run_record


def train_and_register(
    registry: LocalModelRegistry,
    n: int = 4_000,
    seed: int = 42,
    promote: bool = False,
    experiment_log: str | Path | None = "artifacts/experiments/runs.jsonl",
) -> dict:
    """Full pipeline: generate -> validate -> train -> record -> register."""
    df = generate_synthetic(n=n, seed=seed)
    model, run_record = train_model(df, seed=seed)

    # Reference distribution for drift checks = the training population.
    reference = df[FEATURES]
    reference_predictions = model.predict_proba(reference)[:, 1]

    version = registry.register(
        model=model,
        metadata=run_record,
        reference=reference,
        reference_predictions=reference_predictions,
    )
    run_record = {**run_record, "registered_version": version}

    if experiment_log is not None:
        log_path = Path(experiment_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(run_record) + "\n")

    if promote:
        registry.promote(version)
        run_record["promoted_to_production"] = True
    return run_record


def predict_probabilities(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[FEATURES])[:, 1]
