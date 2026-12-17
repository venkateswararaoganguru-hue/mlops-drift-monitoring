import pytest

from app.registry import RegistryError
from app.training import train_and_register, train_model
from app.data import generate_synthetic


def test_training_records_metrics_and_data_hash():
    df = generate_synthetic(n=1_500, seed=42)
    _, record = train_model(df, seed=42)
    assert set(record["metrics"]) >= {"accuracy", "f1", "pr_auc"}
    assert all(0.0 <= record["metrics"][k] <= 1.0 for k in ("accuracy", "f1", "pr_auc"))
    assert len(record["data_hash"]) == 64  # sha256 hex
    assert record["params"]["seed"] == 42


def test_registry_versions_increment_and_promotion(registry):
    first = train_and_register(registry, n=1_200, seed=42, experiment_log=None)
    second = train_and_register(registry, n=1_200, seed=43, experiment_log=None)
    assert first["registered_version"] == 1
    assert second["registered_version"] == 2
    assert registry.production_version() is None

    registry.promote(1)
    assert registry.production_version() == 1
    result = registry.promote(2)
    assert result == {"production_version": 2, "previous_version": 1}
    index = registry.list_versions()
    assert index["versions"]["1"]["stage"] == "archived"
    assert index["versions"]["2"]["stage"] == "production"


def test_load_production_returns_model_and_reference(trained_registry):
    model, metadata, reference, reference_predictions = trained_registry.load_production()
    assert metadata["version"] == 1
    assert len(reference) == 1_500
    assert len(reference_predictions) == 1_500
    assert hasattr(model, "predict_proba")


def test_promote_unknown_version_raises(registry):
    with pytest.raises(RegistryError):
        registry.promote(99)
