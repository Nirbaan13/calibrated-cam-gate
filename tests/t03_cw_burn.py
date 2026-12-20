"""Test T3: Small tangential burn along-track shift after k orbits matches 3 * dv * k * T within 1%."""

from __future__ import annotations

import numpy as np
from sim.constants import MU_EARTH, R_EARTH
from sim.propagators import ForceModel, coe_to_rv, propagate, rtn_matrix


def test_t03_cw_tangential_burn_shift():
    a = R_EARTH + 550e3
    period = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    state0 = coe_to_rv(a=a, e=0.0, inc=np.deg2rad(53.0), raan=0.0, argp=0.0, nu=0.0)

    dv_mag = 0.01  # 1 cm/s tangential burn
    Q0 = rtn_matrix(state0)
    dv_eci = Q0.T @ np.array([0.0, dv_mag, 0.0])

    state_burn = state0.copy()
    state_burn[3:] += dv_eci

    model = ForceModel(use_j2=False, use_drag=False)

    for k in (1, 5, 10):
        dt = k * period
        s_nom = propagate(state0, dt=dt, model=model)
        s_man = propagate(state_burn, dt=dt, model=model)

        Q_end = rtn_matrix(s_nom)
        dr_rtn = Q_end @ (s_man[:3] - s_nom[:3])

        # CW prediction: along-track y = -3 * dv * k * T, radial x = 0 at whole orbits
        expected_along = -3.0 * dv_mag * dt
        rel_err = abs(dr_rtn[1] - expected_along) / abs(expected_along)
        assert rel_err < 0.01, (
            f"k={k} orbits: along-track shift {dr_rtn[1]:.2f} m vs expected {expected_along:.2f} m "
            f"(rel_err={100*rel_err:.3f}%)"
        )
        assert abs(dr_rtn[0]) < 1.0, f"k={k} orbits: radial shift {dr_rtn[0]:.3f} m not near 0"
