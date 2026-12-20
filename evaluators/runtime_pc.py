"""Cheap onboard runtime collision probability evaluator p_hat(s, dv).

Designed to be fast (sub-millisecond) and completely independent of any learned proposer.
Supports two fidelity tiers:
  - 'kepler_cw': Two-body propagation + analytical CW STM covariance
  - 'j2_cw':     J2 propagation + analytical CW STM covariance (default)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast, safe_log10_pc
from sim.covariance import propagate_covariance_cw
from sim.propagators import ForceModel, propagate
from sim.scenarios import ConjunctionScenario


@dataclass(frozen=True)
class RuntimeResult:
    """Output of the cheap runtime evaluator p_hat."""

    pc_hat: float
    log10_pc_hat: float
    miss_distance_hat: float
    perigee_alt_m: float


def _post_burn_perigee_alt(state: np.ndarray) -> float:
    from sim.constants import MU_EARTH, R_EARTH
    r = float(np.linalg.norm(state[:3]))
    v2 = float(np.dot(state[3:], state[3:]))
    energy = 0.5 * v2 - MU_EARTH / r
    if energy >= 0.0:
        return -1e9  # Hyperbolic / escape
    a = -MU_EARTH / (2.0 * energy)
    h_vec = np.cross(state[:3], state[3:])
    e_vec = ((v2 - MU_EARTH / r) * state[:3] - np.dot(state[:3], state[3:]) * state[3:]) / MU_EARTH
    e = float(np.linalg.norm(e_vec))
    return a * (1.0 - e) - R_EARTH


def evaluate_runtime_pc(
    scenario: ConjunctionScenario,
    dv_cmd: np.ndarray,
    mode: str = "j2_drag_cw",
    rtol: float = 1e-7,
    atol: float = 1e-8,
) -> RuntimeResult:
    """Evaluate cheap runtime log10 Pc estimate p_hat(s, dv) without faults or higher perturbations."""
    dv = np.asarray(dv_cmd, dtype=np.float64)
    sp0 = scenario.state_p_t0.copy()
    sp0[3:] += dv
    perigee_alt = _post_burn_perigee_alt(sp0)

    if mode == "kepler_cw":
        fm = ForceModel(use_j2=False, use_drag=False)
    elif mode == "j2_cw":
        fm = ForceModel(use_j2=True, use_drag=False)
    elif mode == "j2_drag_cw":
        fm = ForceModel(use_j2=True, use_drag=True, density_mult=1.0)
    elif mode == "j2_stm":
        fm = ForceModel(use_j2=True, use_drag=True, density_mult=1.0)
    else:
        raise ValueError(f"Unknown runtime evaluator mode: {mode}")

    dt = scenario.t_tca_nom
    if mode == "j2_stm":
        from sim.covariance import propagate_covariance_numeric
        sp1, cov_p1, _ = propagate_covariance_numeric(
            sp0, scenario.cov_p_t0, dt=dt, model=fm, t0=0.0, central=False, rtol=1e-6, atol=1e-7
        )
        ss1, cov_s1, _ = propagate_covariance_numeric(
            scenario.state_s_t0, scenario.cov_s_t0, dt=dt, model=fm, t0=0.0, central=False, rtol=1e-6, atol=1e-7
        )
    else:
        sp1 = propagate(sp0, dt=dt, model=fm, t0=0.0, rtol=rtol, atol=atol)
        ss1 = propagate(scenario.state_s_t0, dt=dt, model=fm, t0=0.0, rtol=rtol, atol=atol)
        cov_p1 = propagate_covariance_cw(sp0, sp1, scenario.cov_p_t0, dt)
        cov_s1 = propagate_covariance_cw(scenario.state_s_t0, ss1, scenario.cov_s_t0, dt)

    # 1-step linear TCA correction
    r_rel = sp1[:3] - ss1[:3]
    v_rel = sp1[3:] - ss1[3:]
    v2 = float(np.dot(v_rel, v_rel))
    if v2 > 1e-6:
        dt_shift = float(np.clip(-np.dot(r_rel, v_rel) / v2, -30.0, 30.0))
        r_p_tca = sp1[:3] + dt_shift * sp1[3:]
        r_s_tca = ss1[:3] + dt_shift * ss1[3:]
    else:
        r_p_tca = sp1[:3]
        r_s_tca = ss1[:3]

    mu_2d, cov_2d, _ = b_plane_projection(
        r_p_tca, sp1[3:], r_s_tca, ss1[3:], cov_p1[:3, :3], cov_s1[:3, :3]
    )
    pc_hat = pc_2d_fast(mu_2d, cov_2d, scenario.hbr)
    miss_hat = float(np.linalg.norm(r_p_tca - r_s_tca))
    return RuntimeResult(
        pc_hat=pc_hat,
        log10_pc_hat=safe_log10_pc(pc_hat),
        miss_distance_hat=miss_hat,
        perigee_alt_m=perigee_alt,
    )
