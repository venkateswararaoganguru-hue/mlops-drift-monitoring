"""Synthetic data generation and schema validation.

All data in this project is synthetic and generated locally with a fixed
seed. No employer, customer, or other real-world data is used anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TARGET = "default_risk"

# Feature schema: name -> (min, max, integer-valued?)
FEATURE_SCHEMA: dict[str, tuple[float, float, bool]] = {
    "age": (18, 90, True),
    "annual_income": (10_000, 300_000, False),
    "credit_utilization": (0.0, 1.0, False),
    "num_open_accounts": (0, 30, True),
    "tenure_months": (0, 360, True),
    "transaction_count_30d": (0, 500, True),
    "avg_transaction_amount": (0.0, 5_000.0, False),
    "late_payments_12m": (0, 12, True),
}
FEATURES: list[str] = list(FEATURE_SCHEMA)


def generate_synthetic(
    n: int = 4_000,
    seed: int = 42,
    shifted: bool = False,
) -> pd.DataFrame:
    """Generate a seeded synthetic credit-risk-style dataset.

    With ``shifted=True`` the feature distributions move (lower income,
    higher credit utilization, more late payments) to simulate the kind
    of population drift a monitoring system should catch. The label is
    drawn from a logistic model of the features, so a shifted batch also
    shifts the true risk rate.
    """
    rng = np.random.default_rng(seed)

    if shifted:
        age = rng.normal(40, 11, n)
        income = rng.lognormal(mean=10.75, sigma=0.55, size=n)  # lower
        utilization = rng.beta(3.5, 3.5, n)  # higher
        late = rng.poisson(1.8, n)  # more late payments
        txn_count = rng.poisson(50, n)
        avg_txn = rng.lognormal(mean=4.3, sigma=0.7, size=n)
    else:
        age = rng.normal(44, 12, n)
        income = rng.lognormal(mean=11.0, sigma=0.55, size=n)
        utilization = rng.beta(2.2, 5.0, n)
        late = rng.poisson(0.8, n)
        txn_count = rng.poisson(55, n)
        avg_txn = rng.lognormal(mean=4.4, sigma=0.7, size=n)

    df = pd.DataFrame(
        {
            "age": np.clip(np.round(age), 18, 90),
            "annual_income": np.clip(income, 10_000, 300_000),
            "credit_utilization": np.clip(utilization, 0.0, 1.0),
            "num_open_accounts": np.clip(rng.poisson(6, n), 0, 30),
            "tenure_months": np.clip(rng.gamma(shape=3.0, scale=24.0, size=n).round(), 0, 360),
            "transaction_count_30d": np.clip(txn_count, 0, 500),
            "avg_transaction_amount": np.clip(avg_txn, 0.0, 5_000.0),
            "late_payments_12m": np.clip(late, 0, 12),
        }
    )

    logit = (
        -1.8
        + 4.0 * df["credit_utilization"]
        + 0.9 * df["late_payments_12m"]
        - 0.00002 * df["annual_income"]
        + 0.08 * df["num_open_accounts"]
        - 0.008 * df["tenure_months"]
        - 0.02 * df["age"]
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    df[TARGET] = (rng.random(n) < prob).astype(int)
    return df


@dataclass
class ValidationReport:
    passed: bool
    errors: list[str] = field(default_factory=list)
    row_count: int = 0

    def summary(self) -> str:
        if self.passed:
            return f"validation passed ({self.row_count} rows)"
        lines = [f"validation FAILED ({self.row_count} rows):"]
        lines += [f"  - {e}" for e in self.errors]
        return "\n".join(lines)


def validate_dataframe(
    df: pd.DataFrame,
    require_target: bool = False,
    max_missing_rate: float = 0.05,
) -> ValidationReport:
    """Validate a batch against the feature schema.

    Checks: non-empty, required columns present, numeric types,
    per-column missing rate, and value ranges. Every failure is listed
    explicitly so a bad batch produces a clear report instead of a
    silent downstream error.
    """
    errors: list[str] = []
    required = FEATURES + ([TARGET] if require_target else [])

    if df is None or len(df) == 0:
        return ValidationReport(passed=False, errors=["batch is empty"], row_count=0)

    for col in required:
        if col not in df.columns:
            errors.append(f"missing required column: {col}")

    for col in [c for c in required if c in df.columns]:
        series = df[col]
        missing_rate = float(series.isna().mean())
        if missing_rate > max_missing_rate:
            errors.append(
                f"{col}: missing rate {missing_rate:.1%} exceeds "
                f"limit {max_missing_rate:.1%}"
            )
        numeric = pd.to_numeric(series, errors="coerce")
        non_numeric = int(numeric.isna().sum() - series.isna().sum())
        if non_numeric > 0:
            errors.append(f"{col}: {non_numeric} non-numeric value(s)")
            continue
        if col in FEATURE_SCHEMA:
            lo, hi, _ = FEATURE_SCHEMA[col]
            below = int((numeric < lo).sum())
            above = int((numeric > hi).sum())
            if below or above:
                errors.append(
                    f"{col}: {below + above} value(s) outside range [{lo}, {hi}]"
                )
        if col == TARGET:
            bad = sorted(set(numeric.dropna().unique()) - {0, 1})
            if bad:
                errors.append(f"{TARGET}: values must be 0/1, found {bad}")

    return ValidationReport(passed=not errors, errors=errors, row_count=len(df))
