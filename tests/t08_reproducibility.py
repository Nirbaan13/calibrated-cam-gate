"""Test T8: Fixed seeds produce bitwise-identical propagator and regime outputs."""

from __future__ import annotations

import numpy as np
from sim.constants import R_EARTH
from sim.propagators import coe_to_rv, propagate, regime_force_model


def test_t08_bitwise_reproducibility():
    def run_once(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        model = regime_force_model("R5", rng=rng)
        a = R_EARTH + rng.uniform(400e3, 800e3)
        inc = rng.uniform(np.deg2rad(30.0), np.deg2rad(98.0))
        s0 = coe_to_rv(a=a, e=0.003, inc=inc, raan=rng.uniform(0, 6.28), argp=0.4, nu=1.1)
        return propagate(s0, dt=5400.0, model=model)

    out1 = run_once(12345)
    out2 = run_once(12345)
    assert np.array_equal(out1, out2), "Outputs are not bitwise-identical for identical seeds"
