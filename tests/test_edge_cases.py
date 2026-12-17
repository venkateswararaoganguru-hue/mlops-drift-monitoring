"""Edge cases for drift statistics on degenerate inputs."""

import numpy as np
import pytest

from app.drift import population_stability_index


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError):
        population_stability_index(np.array([]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        population_stability_index(np.array([1.0, 2.0]), np.array([]))


def test_psi_constant_reference():
    reference = np.full(1_000, 5.0)
    assert population_stability_index(reference, np.full(500, 5.0)) == 0.0
    assert population_stability_index(reference, np.full(500, 9.0)) == 1.0
