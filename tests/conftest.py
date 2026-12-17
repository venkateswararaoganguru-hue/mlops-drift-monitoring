import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.registry import LocalModelRegistry
from app.training import train_and_register


@pytest.fixture()
def registry(tmp_path):
    return LocalModelRegistry(tmp_path / "registry")


@pytest.fixture()
def trained_registry(registry):
    train_and_register(registry, n=1_500, seed=42, promote=True, experiment_log=None)
    return registry


@pytest.fixture()
def client(trained_registry):
    app = create_app(registry_dir=str(trained_registry.root), bootstrap=False)
    with TestClient(app) as test_client:
        yield test_client
