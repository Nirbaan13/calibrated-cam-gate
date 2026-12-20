"""G0 sanity check: fast, lambda-independent verification of candidate maneuver dv."""

from __future__ import annotations

import numpy as np
from sim.scenarios import ConjunctionScenario


def sanity_g0(scenario: ConjunctionScenario, dv: np.ndarray, burn_time: float = 0.0) -> bool:
    """Check finite values, thruster magnitude limit, and valid burn window."""
    dv_arr = np.asarray(dv, dtype=np.float64)
    if dv_arr.shape != (3,):
        return False
    if not np.all(np.isfinite(dv_arr)):
        return False
    if float(np.linalg.norm(dv_arr)) > scenario.dv_max + 1e-12:
        return False
    if burn_time < 0.0 or burn_time >= scenario.t_tca_nom:
        return False
    return True
