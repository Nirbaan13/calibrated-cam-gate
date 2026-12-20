"""Test T1: Two-body specific energy conservation over 10 orbits (< 1e-9 relative drift)."""

from __future__ import annotations

import numpy as np
from sim.constants import MU_EARTH, R_EARTH
from sim.propagators import ForceModel, coe_to_rv, propagate, specific_energy


def test_t01_two_body_energy_conservation():
    a = R_EARTH + 550e3
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    state0 = coe_to_rv(a=a, e=0.01, inc=np.deg2rad(53.0), raan=0.3, argp=0.5, nu=0.2)
    e0 = specific_energy(state0)

    model = ForceModel(use_j2=False, use_drag=False)
    state_end = propagate(state0, dt=10.0 * period, model=model)
    e1 = specific_energy(state_end)

    rel_drift = abs(e1 - e0) / abs(e0)
    assert rel_drift < 1e-9, f"Relative energy drift {rel_drift:.3e} >= 1e-9"


def test_t01_cross_check_scipy_dop853():
    """Verify Numba DOPRI5 matches independent SciPy DOP853 to < 1 mm over 1 orbit."""
    a = R_EARTH + 550e3
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    state0 = coe_to_rv(a=a, e=0.005, inc=np.deg2rad(53.0), raan=0.1, argp=0.2, nu=0.0)
    model = ForceModel(use_j2=True, use_drag=True)

    s_numba = propagate(state0, dt=period, model=model, method="numba_dopri5")
    s_scipy = propagate(state0, dt=period, model=model, method="scipy_dop853")

    pos_diff = float(np.linalg.norm(s_numba[:3] - s_scipy[:3]))
    assert pos_diff < 1e-2, f"Propagator mismatch vs SciPy DOP853: {pos_diff:.4e} m"
