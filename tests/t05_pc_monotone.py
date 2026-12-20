"""Test T5: Pc monotonically decreases as miss distance grows (other terms fixed)."""

from __future__ import annotations

import numpy as np
from evaluators.encounter_plane import pc_2d_fast


def test_t05_pc_monotone_in_miss_distance():
    cov = np.array([[150.0**2, 0.25 * 150.0 * 90.0], [0.25 * 150.0 * 90.0, 90.0**2]])
    R = 15.0
    direction = np.array([0.8, 0.6])
    distances = np.linspace(0.0, 2000.0, 41)

    pcs = [pc_2d_fast(d * direction, cov, R) for d in distances]
    for i in range(len(pcs) - 1):
        assert pcs[i] >= pcs[i + 1], (
            f"Pc increased from d={distances[i]} ({pcs[i]:.6e}) to d={distances[i+1]} ({pcs[i+1]:.6e})"
        )
    assert pcs[0] > 1e-3 and pcs[-1] < 1e-12
