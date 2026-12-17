"""Local file-based model registry.

This is a deliberate stand-in that demonstrates the registry pattern
(versioned entries, stage promotion, production pointer, metadata) with
plain files, so the whole lifecycle runs locally with no cloud account.
In production the same interface maps to MLflow Model Registry or Azure
ML model registry -- see the README's scale-out section. That mapping is
design, not implemented code here.

Layout under the registry directory::

    registry.json                  index of versions + production pointer
    models/v1/model.pkl            pickled sklearn pipeline
    models/v1/metadata.json        params, metrics, data hash, timestamps
    models/v1/reference.csv        reference feature batch for drift checks
    models/v1/reference_predictions.npy
"""

from __future__ import annotations

import json
import pickle
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


class RegistryError(RuntimeError):
    pass


class LocalModelRegistry:
    def __init__(self, root: str | Path = "artifacts/registry"):
        self.root = Path(root)
        self._lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)

    # -- index handling -------------------------------------------------
    @property
    def _index_path(self) -> Path:
        return self.root / "registry.json"

    def _load_index(self) -> dict:
        if not self._index_path.exists():
            return {"versions": {}, "production_version": None}
        return json.loads(self._index_path.read_text())

    def _save_index(self, index: dict) -> None:
        self._index_path.write_text(json.dumps(index, indent=2))

    # -- public API -----------------------------------------------------
    def register(
        self,
        model,
        metadata: dict,
        reference: pd.DataFrame,
        reference_predictions: np.ndarray,
    ) -> int:
        """Register a trained model as the next version. Returns version."""
        with self._lock:
            index = self._load_index()
            version = max((int(v) for v in index["versions"]), default=0) + 1
            version_dir = self.root / "models" / f"v{version}"
            version_dir.mkdir(parents=True, exist_ok=True)

            with open(version_dir / "model.pkl", "wb") as fh:
                pickle.dump(model, fh)
            reference.to_csv(version_dir / "reference.csv", index=False)
            np.save(version_dir / "reference_predictions.npy", reference_predictions)

            entry = {
                **metadata,
                "version": version,
                "stage": "staging",
                "registered_at": datetime.now(timezone.utc).isoformat(),
            }
            (version_dir / "metadata.json").write_text(json.dumps(entry, indent=2))
            index["versions"][str(version)] = {
                "stage": "staging",
                "registered_at": entry["registered_at"],
                "metrics": entry.get("metrics", {}),
            }
            self._save_index(index)
            return version

    def promote(self, version: int) -> dict:
        """Promote a version to production, archiving the previous one."""
        with self._lock:
            index = self._load_index()
            if str(version) not in index["versions"]:
                raise RegistryError(f"version {version} is not registered")
            previous = index["production_version"]
            if previous is not None and str(previous) in index["versions"]:
                index["versions"][str(previous)]["stage"] = "archived"
            index["versions"][str(version)]["stage"] = "production"
            index["production_version"] = version
            self._save_index(index)
            return {"production_version": version, "previous_version": previous}

    def production_version(self) -> int | None:
        return self._load_index()["production_version"]

    def list_versions(self) -> dict:
        return self._load_index()

    def load_production(self) -> tuple[object, dict, pd.DataFrame, np.ndarray]:
        """Return (model, metadata, reference_df, reference_predictions)."""
        version = self.production_version()
        if version is None:
            raise RegistryError("no production model registered yet")
        version_dir = self.root / "models" / f"v{version}"
        with open(version_dir / "model.pkl", "rb") as fh:
            model = pickle.load(fh)  # noqa: S301 - own artifact, see README
        metadata = json.loads((version_dir / "metadata.json").read_text())
        reference = pd.read_csv(version_dir / "reference.csv")
        reference_predictions = np.load(version_dir / "reference_predictions.npy")
        return model, metadata, reference, reference_predictions
