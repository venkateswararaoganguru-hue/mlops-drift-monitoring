"""Data and prediction drift detection: PSI, KS statistic, trigger logic.

Both statistics are implemented directly with numpy (no scipy needed):

- PSI (Population Stability Index) compares binned proportions between a
  reference and a current batch. Rule of thumb: < 0.10 stable,
  0.10-0.25 moderate shift, > 0.25 significant shift.
- KS (Kolmogorov-Smirnov) statistic is the maximum gap between the two
  empirical CDFs, in [0, 1]. Larger means the distributions differ more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.data import FEATURES


@dataclass(frozen=True)
class DriftThresholds:
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    ks_alert: float = 0.20
    # Retraining triggers when any single feature alerts, or when at
    # least this many features are at warning level or above.
    warn_feature_count: int = 2


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """PSI of ``current`` against ``reference`` using reference quantiles."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI requires non-empty reference and current samples")

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 3:
        # Near-constant reference: fall back to a small absolute shift check.
        return 0.0 if np.allclose(reference.mean(), current.mean()) else 1.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.maximum(ref_counts / len(reference), epsilon)
    cur_pct = np.maximum(cur_counts / len(current), epsilon)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max ECDF gap)."""
    reference = np.sort(np.asarray(reference, dtype=float))
    current = np.sort(np.asarray(current, dtype=float))
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("KS requires non-empty reference and current samples")

    grid = np.concatenate([reference, current])
    ref_cdf = np.searchsorted(reference, grid, side="right") / len(reference)
    cur_cdf = np.searchsorted(current, grid, side="right") / len(current)
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


def _status(psi: float, thresholds: DriftThresholds) -> str:
    if psi >= thresholds.psi_alert:
        return "alert"
    if psi >= thresholds.psi_warn:
        return "warning"
    return "stable"


def assess_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    reference_predictions: np.ndarray | None = None,
    current_predictions: np.ndarray | None = None,
    thresholds: DriftThresholds = DriftThresholds(),
) -> dict:
    """Compare a current batch against the reference distribution.

    Returns a JSON-serializable report with per-feature PSI/KS, optional
    prediction drift, and a retraining-trigger decision with reasons.
    """
    features: dict[str, dict] = {}
    reasons: list[str] = []
    warning_or_above: list[str] = []

    for col in FEATURES:
        psi = population_stability_index(reference[col].to_numpy(), current[col].to_numpy())
        ks = ks_statistic(reference[col].to_numpy(), current[col].to_numpy())
        status = _status(psi, thresholds)
        features[col] = {
            "psi": round(psi, 4),
            "ks": round(ks, 4),
            "status": status,
            "reference_mean": round(float(reference[col].mean()), 4),
            "current_mean": round(float(current[col].mean()), 4),
        }
        if status != "stable":
            warning_or_above.append(col)
        if psi >= thresholds.psi_alert:
            reasons.append(f"{col} PSI {psi:.3f} >= alert threshold {thresholds.psi_alert}")
        if ks >= thresholds.ks_alert:
            reasons.append(f"{col} KS {ks:.3f} >= alert threshold {thresholds.ks_alert}")

    prediction: dict | None = None
    if reference_predictions is not None and current_predictions is not None:
        pred_psi = population_stability_index(
            np.asarray(reference_predictions), np.asarray(current_predictions)
        )
        prediction = {
            "psi": round(pred_psi, 4),
            "status": _status(pred_psi, thresholds),
            "reference_mean_probability": round(float(np.mean(reference_predictions)), 4),
            "current_mean_probability": round(float(np.mean(current_predictions)), 4),
        }
        if pred_psi >= thresholds.psi_alert:
            reasons.append(
                f"prediction PSI {pred_psi:.3f} >= alert threshold {thresholds.psi_alert}"
            )

    if len(warning_or_above) >= thresholds.warn_feature_count and not reasons:
        reasons.append(
            f"{len(warning_or_above)} features at warning level or above: "
            + ", ".join(warning_or_above)
        )

    trigger = len(reasons) > 0
    return {
        "features": features,
        "prediction_drift": prediction,
        "drifted_features": warning_or_above,
        "trigger_retraining": trigger,
        "reasons": reasons if trigger else ["no feature or prediction drift above thresholds"],
        "thresholds": {
            "psi_warn": thresholds.psi_warn,
            "psi_alert": thresholds.psi_alert,
            "ks_alert": thresholds.ks_alert,
            "warn_feature_count": thresholds.warn_feature_count,
        },
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
    }
