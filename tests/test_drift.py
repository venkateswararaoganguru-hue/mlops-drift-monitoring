import numpy as np

from app.data import generate_synthetic
from app.drift import assess_drift, ks_statistic, population_stability_index


def test_psi_near_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 5_000)
    assert population_stability_index(sample, sample.copy()) < 0.01


def test_psi_high_for_shifted_distribution():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 5_000)
    shifted = rng.normal(1.5, 1, 5_000)
    assert population_stability_index(reference, shifted) > 0.25


def test_ks_zero_for_identical_and_high_for_shifted():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 5_000)
    assert ks_statistic(reference, reference.copy()) == 0.0
    assert ks_statistic(reference, rng.normal(2.0, 1, 5_000)) > 0.5


def test_trigger_fires_on_shifted_batch():
    reference = generate_synthetic(n=2_000, seed=42)
    current = generate_synthetic(n=1_000, seed=7, shifted=True)
    report = assess_drift(reference, current)
    assert report["trigger_retraining"] is True
    assert report["drifted_features"]
    assert report["reasons"]


def test_trigger_does_not_fire_on_same_distribution_batch():
    reference = generate_synthetic(n=2_000, seed=42)
    current = generate_synthetic(n=1_000, seed=123, shifted=False)
    report = assess_drift(reference, current)
    assert report["trigger_retraining"] is False
