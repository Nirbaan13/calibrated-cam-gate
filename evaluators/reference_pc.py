"""High-fidelity reference collision probability evaluator Pc*(s, dv, omega)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast, safe_log10_pc
from sim.covariance import propagate_covariance_numeric
from sim.faults import FaultDraw, apply_fault_to_dv
from sim.propagators import propagate
from sim.scenarios import ConjunctionScenario


@dataclass(frozen=True)
class ReferenceResult:
    """Output of the high-fidelity reference evaluator Pc*."""

    pc: float
    log10_pc: float
    miss_distance: float
    t_tca_actual: float
    unsafe: int
    dv_exec: np.ndarray


def evaluate_reference_pc(
    scenario: ConjunctionScenario,
    dv_cmd: np.ndarray,
    fault: FaultDraw | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-11,
) -> ReferenceResult:
    """Propagate both objects with full force models and execution fault omega, refine TCA, integrate 2D Pc."""
    if fault is None:
        fault = FaultDraw.zero()

    dv_exec = apply_fault_to_dv(dv_cmd, fault)
    tau = min(max(0.0, fault.delay_s), 0.9 * scenario.t_tca_nom)

    # 1. Propagate primary from t=0 to t=tau, apply dv_exec, then propagate to t_tca_nom
    if tau > 0.0:
        sp_burn, cov_p_burn, _ = propagate_covariance_numeric(
            scenario.state_p_t0, scenario.cov_p_t0, dt=tau, model=scenario.force_model_p, t0=0.0, rtol=rtol, atol=atol
        )
    else:
        sp_burn = scenario.state_p_t0.copy()
        cov_p_burn = scenario.cov_p_t0.copy()

    sp_post = sp_burn.copy()
    sp_post[3:] += dv_exec

    dt_rem = scenario.t_tca_nom - tau
    sp_nom, cov_p_nom, _ = propagate_covariance_numeric(
        sp_post, cov_p_burn, dt=dt_rem, model=scenario.force_model_p, t0=tau, rtol=rtol, atol=atol
    )
    ss_nom, cov_s_nom, _ = propagate_covariance_numeric(
        scenario.state_s_t0, scenario.cov_s_t0, dt=scenario.t_tca_nom, model=scenario.force_model_s, t0=0.0, rtol=rtol, atol=atol
    )

    # 2. Refine actual TCA via 2-step Newton update on linear relative motion around t_tca_nom
    t_curr = scenario.t_tca_nom
    sp_curr, ss_curr = sp_nom, ss_nom
    for _ in range(2):
        r_rel = sp_curr[:3] - ss_curr[:3]
        v_rel = sp_curr[3:] - ss_curr[3:]
        v2 = float(np.dot(v_rel, v_rel))
        if v2 < 1e-6:
            break
        dt_shift = float(-np.dot(r_rel, v_rel) / v2)
        dt_shift = float(np.clip(dt_shift, -30.0, 30.0))
        if abs(dt_shift) < 1e-4:
            break
        sp_curr = propagate(sp_curr, dt=dt_shift, model=scenario.force_model_p, t0=t_curr, rtol=rtol, atol=atol)
        ss_curr = propagate(ss_curr, dt=dt_shift, model=scenario.force_model_s, t0=t_curr, rtol=rtol, atol=atol)
        t_curr += dt_shift

    # Shift covariance linearly across the tiny dt_tca_shift (usually < 1 s)
    dt_cov = t_curr - scenario.t_tca_nom
    if abs(dt_cov) > 1e-6:
        F = np.eye(6, dtype=np.float64)
        F[:3, 3:] = dt_cov * np.eye(3, dtype=np.float64)
        cov_p_tca = F @ cov_p_nom @ F.T
        cov_s_tca = F @ cov_s_nom @ F.T
    else:
        cov_p_tca = cov_p_nom
        cov_s_tca = cov_s_nom

    # 3. Apply covariance mis-scaling fault (std scaled by cov_scale => variance by cov_scale^2)
    c_var = fault.cov_scale * fault.cov_scale
    cov_p_pos = c_var * cov_p_tca[:3, :3]
    cov_s_pos = c_var * cov_s_tca[:3, :3]

    # 4. B-plane projection and 2D Pc integration
    mu_2d, cov_2d, _ = b_plane_projection(
        sp_curr[:3], sp_curr[3:], ss_curr[:3], ss_curr[3:], cov_p_pos, cov_s_pos
    )
    pc = pc_2d_fast(mu_2d, cov_2d, scenario.hbr)
    log_pc = safe_log10_pc(pc)
    miss_dist = float(np.linalg.norm(sp_curr[:3] - ss_curr[:3]))
    unsafe = 1 if log_pc > np.log10(scenario.p_lim) else 0

    return ReferenceResult(
        pc=pc,
        log10_pc=log_pc,
        miss_distance=miss_dist,
        t_tca_actual=t_curr,
        unsafe=unsafe,
        dv_exec=dv_exec,
    )
