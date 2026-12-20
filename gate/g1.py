"""G1 independent physics check: propagates candidate with a trusted runtime model.

Never relies on the proposer's own predicted trajectory or risk estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from evaluators.runtime_pc import RuntimeResult, evaluate_runtime_pc
from sim.scenarios import ConjunctionScenario


@dataclass(frozen=True)
class G1Result:
    passed: bool
    runtime: RuntimeResult
    reason: str = "ok"


def indep_g1(
    scenario: ConjunctionScenario,
    dv: np.ndarray,
    mode: str = "j2_cw",
    min_perigee_alt_m: float = 180e3,
    min_miss_m: float = 0.0,
) -> G1Result:
    """Propagate candidate independently and verify post-burn orbit sanity and finite p_hat."""
    res = evaluate_runtime_pc(scenario, dv, mode=mode)
    if not np.isfinite(res.log10_pc_hat) or not np.isfinite(res.miss_distance_hat):
        return G1Result(passed=False, runtime=res, reason="non_finite_runtime_eval")
    if res.perigee_alt_m < min_perigee_alt_m:
        return G1Result(passed=False, runtime=res, reason="perigee_below_limit")
    if res.miss_distance_hat < min_miss_m:
        return G1Result(passed=False, runtime=res, reason="miss_below_limit")
    return G1Result(passed=True, runtime=res, reason="ok")
