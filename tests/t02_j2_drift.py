"""Test T2: J2 secular nodal drift (550 km, 53 deg, 2 days) within 1% of -4.489 deg/day."""

from __future__ import annotations

import numpy as np
from sim.constants import J2, MU_EARTH, R_EARTH
from sim.propagators import ForceModel, coe_to_rv, propagate, rv_to_coe


def test_t02_j2_nodal_drift():
    a = R_EARTH + 550e3
    e = 0.001
    inc = np.deg2rad(53.0)
    p = a * (1.0 - e * e)
    n = np.sqrt(MU_EARTH / (a**3))

    # Analytic secular RAAN drift [deg/day]
    raan_dot_analytic = np.rad2deg(-1.5 * n * J2 * ((R_EARTH / p) ** 2) * np.cos(inc)) * 86400.0
    assert abs(raan_dot_analytic - (-4.489)) < 0.02

    state0 = coe_to_rv(a=a, e=e, inc=inc, raan=np.deg2rad(40.0), argp=0.0, nu=0.0)
    raan0 = rv_to_coe(state0)["raan"]

    model = ForceModel(use_j2=True, use_drag=False)
    dt = 2.0 * 86400.0
    state_end = propagate(state0, dt=dt, model=model)
    raan1 = rv_to_coe(state_end)["raan"]

    # Unwrap angle difference
    d_raan = (raan1 - raan0 + np.pi) % (2.0 * np.pi) - np.pi
    raan_dot_num = np.rad2deg(d_raan) / 2.0

    rel_err = abs(raan_dot_num - raan_dot_analytic) / abs(raan_dot_analytic)
    assert rel_err < 0.01, (
        f"J2 nodal drift {raan_dot_num:.4f} deg/day differs from analytic "
        f"{raan_dot_analytic:.4f} deg/day by {100*rel_err:.2f}% (> 1%)"
    )
