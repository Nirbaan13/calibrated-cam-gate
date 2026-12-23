"""Chance-constrained and robust CAM baselines under declared execution & covariance uncertainty.

Provides two classical baselines for Acta Astronautica comparison:
  1. Fixed-target optimizer (P3 recursive polynomial at target log10 Pc in {-5, -6, -7, -8})
  2. Chance-constrained / robust CAM: explicitly inflates covariance and shrinks burn
     effectiveness according to the declared FaultEnvelope (worst-case or empirical
     (1 - alpha)-quantile over execution faults), without conformal calibration.
"""

from __future__ import annotations

import numpy as np

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast
from evaluators.runtime_pc import evaluate_runtime_pc
from proposers.polynomial import solve_cam_recursive_poly
from sim.faults import FaultEnvelope
from sim.propagators import rtn_matrix
from sim.scenarios import ConjunctionScenario


def propose_fixed_target_cam(
    scenario: ConjunctionScenario,
    target_log10_pc: float,
    iter_cap: int = 8,
) -> np.ndarray:
    """Solve deterministic CAM to a fixed nominal log10(Pc) target using P3 polynomial optimizer."""
    opt = solve_cam_recursive_poly(
        scenario, dv_init=None, target_log10_pc=target_log10_pc, iter_cap=iter_cap
    )
    return opt.dv


def propose_robust_cam(
    scenario: ConjunctionScenario,
    envelope: FaultEnvelope,
    alpha: float = 0.01,
    n_fault_samples: int = 64,
    mode: str = "j2_stm",
    seed: int = 0,
) -> np.ndarray:
    """Chance-constrained / robust tangential CAM baseline under declared FaultEnvelope.

    Models execution scale, pointing error, and covariance inflation directly inside
    a 1D tangential burn search along the optimal +/-T direction:
      - Evaluates the nominal B-plane sensitivity at +/-T.
      - Uses the (1 - alpha) quantile of the envelope's covariance scale and the
        alpha-quantile of effective along-track burn scale s * cos(theta) to compute
        a chance-constrained burn magnitude ||dv|| in [0, dv_max] whose robust runtime
        Pc <= p_lim.
    Note: Does NOT account for unmodelled force-model mismatch or missed burns (which
    are structural limitations of model-based chance-constrained CAM).
    """
    Q0 = rtn_matrix(scenario.state_p_t0)
    t_hat = Q0[1]

    # Pick better tangential sign using a small probe burn
    probe = min(0.1, 0.2 * scenario.dv_max)
    p_plus = evaluate_runtime_pc(scenario, probe * t_hat, mode=mode).log10_pc_hat
    p_minus = evaluate_runtime_pc(scenario, -probe * t_hat, mode=mode).log10_pc_hat
    sign = 1.0 if p_plus <= p_minus else -1.0

    # Sample fault envelope factors (excluding missed burn, which no burn magnitude fixes)
    rng = np.random.default_rng(seed)
    scales = rng.uniform(envelope.scale_min, envelope.scale_max, size=n_fault_samples)
    pts_rad = np.deg2rad(rng.uniform(envelope.pointing_deg_min, envelope.pointing_deg_max, size=n_fault_samples))
    cov_scales = rng.uniform(envelope.cov_scale_min, envelope.cov_scale_max, size=n_fault_samples)

    # Effective tangential burn scale and covariance inflation at (1 - alpha) confidence
    eff_scales = scales * np.cos(pts_rad)
    s_worst = float(np.quantile(eff_scales, max(alpha, 0.01)))
    c_worst = float(np.quantile(cov_scales, min(1.0 - alpha, 0.99)))

    # Binary search on nominal ||dv|| in [0, dv_max] so that under (s_worst, c_worst)
    # the inflated-covariance Pc <= p_lim.
    from dataclasses import replace

    sc_inflated = replace(
        scenario,
        cov_p_t0=c_worst * scenario.cov_p_t0,
        cov_s_t0=c_worst * scenario.cov_s_t0,
    )
    lo, hi = 0.0, float(scenario.dv_max)
    best_dv = sign * hi * t_hat
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        dv_eff = sign * (mid * s_worst) * t_hat
        pc_rob = evaluate_runtime_pc(sc_inflated, dv_eff, mode=mode).pc_hat
        if pc_rob <= scenario.p_lim:
            best_dv = sign * mid * t_hat
            hi = mid
        else:
            lo = mid
    return best_dv
