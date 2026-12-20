"""Analytic CAM proposer (P4) and pre-validated tangential fallback maneuver family."""

from __future__ import annotations

import numpy as np
from evaluators.runtime_pc import evaluate_runtime_pc
from sim.propagators import rtn_matrix
from sim.scenarios import ConjunctionScenario


def propose_analytic_tangential(
    scenario: ConjunctionScenario,
    target_log10_pc: float | None = None,
    mode: str = "j2_cw",
) -> np.ndarray:
    """Closed-form-style tangential burn choosing the better sign (+T vs -T) and minimal magnitude.

    Evaluates a small geometric ladder of tangential magnitudes in RTN so the maneuver
    is cheap, deterministic, and respects scenario.dv_max.
    """
    if target_log10_pc is None:
        target_log10_pc = float(np.log10(scenario.p_lim)) - 0.5  # 0.5 decade nominal margin

    Q0 = rtn_matrix(scenario.state_p_t0)
    t_hat = Q0[1]  # Transverse (along-track) unit vector in ECI

    # Pick sign (+T or -T) that lowers Pc more at a small probe burn
    probe = min(0.05, 0.25 * scenario.dv_max)
    p_plus = evaluate_runtime_pc(scenario, probe * t_hat, mode=mode).log10_pc_hat
    p_minus = evaluate_runtime_pc(scenario, -probe * t_hat, mode=mode).log10_pc_hat
    sign = 1.0 if p_plus <= p_minus else -1.0

    # Binary search for smallest tangential magnitude in [0, dv_max] reaching target_log10_pc
    if evaluate_runtime_pc(scenario, np.zeros(3), mode=mode).log10_pc_hat <= target_log10_pc:
        return np.zeros(3, dtype=np.float64)

    lo, hi = 0.0, scenario.dv_max
    if evaluate_runtime_pc(scenario, sign * hi * t_hat, mode=mode).log10_pc_hat > target_log10_pc:
        return sign * hi * t_hat

    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if evaluate_runtime_pc(scenario, sign * mid * t_hat, mode=mode).log10_pc_hat <= target_log10_pc:
            hi = mid
        else:
            lo = mid
    return sign * hi * t_hat
