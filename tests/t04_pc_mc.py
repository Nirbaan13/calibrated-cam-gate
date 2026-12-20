"""Test T4: 2D Pc integral vs Monte Carlo (within 3 standard errors) and independent dblquad cross-check."""

from __future__ import annotations

import numpy as np
from evaluators.encounter_plane import pc_2d_dblquad, pc_2d_fast, pc_2d_montecarlo


def test_t04_pc_2d_matches_montecarlo_and_dblquad():
    # Exact test case from Section 3.2 of the plan
    mu = np.array([120.0, 40.0])
    sx, sy, rho = 200.0, 80.0, 0.3
    cov = np.array([[sx * sx, rho * sx * sy], [rho * sx * sy, sy * sy]])
    R = 20.0

    p_fast = pc_2d_fast(mu, cov, R)
    p_dbl = pc_2d_dblquad(mu, cov, R)
    p_mc, se_mc = pc_2d_montecarlo(mu, cov, R, n_samples=2_000_000, seed=42)

    # Check Section 3.2 known value (~1.0257e-2)
    assert abs(p_fast - 1.0257e-2) < 1e-5, f"pc_2d_fast={p_fast:.6e} != 1.0257e-2"
    # Two independent numerical integrators must agree to < 1e-9 relative error
    assert abs(p_fast - p_dbl) / p_dbl < 1e-9, f"fast={p_fast:.12e} vs dblquad={p_dbl:.12e}"
    # Numerical integral must agree with Monte Carlo within 3 standard errors
    z_score = abs(p_fast - p_mc) / se_mc
    assert z_score < 3.0, f"2D Pc vs MC z-score={z_score:.2f} >= 3.0 (fast={p_fast:.6e}, mc={p_mc:.6e})"
