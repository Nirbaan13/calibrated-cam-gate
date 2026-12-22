"""Recursive-polynomial / sequential minimum-norm CAM optimizer (P3) and deterministic-cap refiner.

Inspired by Pavanello, Pirovano, Armellin (IEEE TAES 2024, arXiv:2406.01949):
  - Solves min ||dv||_2^2  s.t.  log10 Pc_hat(s, dv) <= target_log10_pc,  ||dv||_2 <= dv_max
  - Uses local B-plane sensitivity / Mahalanobis eigenvector kick + sequential minimum-norm
    linearized projection with deterministic iteration cap (no wall-clock nondeterminism).
  - Supports both cold-start (P3 baseline, dv0 = 0) and warm-start (Stage B refiner, dv0 = c).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast, safe_log10_pc
from evaluators.runtime_pc import evaluate_runtime_pc
from sim.covariance import propagate_covariance_numeric
from sim.propagators import ForceModel, propagate
from sim.scenarios import ConjunctionScenario


@dataclass(frozen=True)
class OptimizerResult:
    dv: np.ndarray              # Optimal 3D ECI delta-v (m/s)
    log10_pc_hat: float         # Runtime log10 Pc at dv
    iterations: int             # Exact number of iterations executed
    converged: bool             # True iff log10_pc_hat <= target_log10_pc and ||dv|| <= dv_max


def _eval_bplane_and_sens(
    scenario: ConjunctionScenario,
    dv: np.ndarray,
    ss1: np.ndarray,
    cov_s1: np.ndarray,
    fm: ForceModel,
    rtol: float = 1e-6,
    atol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate B-plane (mu_2d, cov_2d, B_sens_eci, log10_pc) at candidate dv."""
    sp0 = scenario.state_p_t0.copy()
    sp0[3:] += dv
    dt = scenario.t_tca_nom
    sp1, cov_p1, phi_p = propagate_covariance_numeric(
        sp0, scenario.cov_p_t0, dt=dt, model=fm, t0=0.0, central=False, rtol=rtol, atol=atol
    )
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

    mu_2d, cov_2d, B = b_plane_projection(
        r_p_tca, sp1[3:], r_s_tca, ss1[3:], cov_p1[:3, :3], cov_s1[:3, :3]
    )
    pc = pc_2d_fast(mu_2d, cov_2d, scenario.hbr)
    log_pc = safe_log10_pc(pc)
    B_sens_eci = B @ phi_p[:3, 3:]  # 2x3: d(mu_2d) / d(dv_eci)
    return mu_2d, cov_2d, B_sens_eci, log_pc


def _solve_mahalanobis_subproblem(
    mu_2d: np.ndarray,
    cov_2d: np.ndarray,
    B_sens: np.ndarray,
    dv_curr: np.ndarray,
    hbr: float,
    target_log10_pc: float,
    dv_max: float,
) -> np.ndarray:
    """One recursive polynomial / sequential QCQP step in the linearized B-plane.

    Finds the minimum-norm dv such that the linearized B-plane miss vector
    mu(dv) = mu_2d + B_sens @ (dv - dv_curr) achieves pc_2d(mu(dv), cov_2d, hbr) <= 10^target.
    """
    sinv = np.linalg.inv(cov_2d + 1e-6 * np.eye(2))
    # Constant offset mu_base = mu(0) in the local linear expansion
    mu_base = mu_2d - B_sens @ dv_curr

    # Find required Mahalanobis radius d_req via 1D binary search on exact 2D Pc along dominant axis
    eigvals_s, eigvecs_s = np.linalg.eigh(cov_2d)
    # Direction of max Mahalanobis gain per unit dv: top eigenvector of M = B_sens^T S^-1 B_sens
    M = B_sens.T @ sinv @ B_sens
    m_vals, m_vecs = np.linalg.eigh(M)
    u_dom = m_vecs[:, -1]
    # Orient u_dom to align with mu_base (so we push away from collision rather than across origin)
    g_base = B_sens.T @ (sinv @ mu_base)
    if float(np.dot(u_dom, g_base)) < 0.0:
        u_dom = -u_dom

    # Check if dv = 0 already satisfies target in linearized model
    if safe_log10_pc(pc_2d_fast(mu_base, cov_2d, hbr)) <= target_log10_pc:
        return np.zeros(3, dtype=np.float64)

    # Solve min ||dv||^2 s.t. ||S^{-1/2} (mu_base + B_sens dv)||^2 >= d_req^2
    # First find exact alpha along u_dom so pc(mu_base + B_sens (alpha * u_dom)) == target
    def pc_at_dv(dv_cand: np.ndarray) -> float:
        return safe_log10_pc(pc_2d_fast(mu_base + B_sens @ dv_cand, cov_2d, hbr))

    # Refine direction using exact gradient of log10 Pc at current feasible/infeasible point
    lo, hi = 0.0, dv_max
    if pc_at_dv(hi * u_dom) > target_log10_pc:
        # Even max burn along dominant axis cannot reach target; return max burn along u_dom
        return hi * u_dom

    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if pc_at_dv(mid * u_dom) <= target_log10_pc:
            hi = mid
        else:
            lo = mid
    dv_star = hi * u_dom

    # One exact KKT projection polish step: at dv_star, gradient of d_M^2 is 2 B_sens^T S^-1 mu(dv_star).
    # For min ||dv||^2 s.t. d_M^2 >= const, optimal dv is parallel to B_sens^T S^-1 mu(dv_star).
    for _ in range(3):
        mu_star = mu_base + B_sens @ dv_star
        g = B_sens.T @ (sinv @ mu_star)
        gn = float(np.linalg.norm(g))
        if gn < 1e-12:
            break
        u_kkt = g / gn
        # Line search along u_kkt for exact boundary
        lo2, hi2 = 0.0, min(dv_max, float(np.linalg.norm(dv_star)) * 1.1 + 1e-4)
        if pc_at_dv(hi2 * u_kkt) <= target_log10_pc:
            for _ in range(14):
                mid2 = 0.5 * (lo2 + hi2)
                if pc_at_dv(mid2 * u_kkt) <= target_log10_pc:
                    hi2 = mid2
                else:
                    lo2 = mid2
            cand = hi2 * u_kkt
            if float(np.linalg.norm(cand)) <= float(np.linalg.norm(dv_star)) + 1e-9:
                dv_star = cand
    return dv_star


def solve_cam_recursive_poly(
    scenario: ConjunctionScenario,
    dv_init: np.ndarray | None = None,
    target_log10_pc: float | None = None,
    iter_cap: int = 8,
    tol_log_pc: float = 0.02,
    tol_dv: float = 1e-4,
) -> OptimizerResult:
    """Solve minimum-dv impulsive CAM with deterministic iteration cap `iter_cap`.

    - Cold-start (`dv_init=None`): starts at dv = 0 (P3 baseline).
    - Warm-start (`dv_init=c`): starts from proposer candidate c (Stage B refiner).
    """
    if target_log10_pc is None:
        target_log10_pc = float(np.log10(scenario.p_lim)) - 0.15

    fm = ForceModel(use_j2=True, use_drag=True, density_mult=1.0)
    dt = scenario.t_tca_nom
    # Precompute secondary once (independent of primary dv)
    ss1, cov_s1, _ = propagate_covariance_numeric(
        scenario.state_s_t0, scenario.cov_s_t0, dt=dt, model=fm, t0=0.0, central=False, rtol=1e-6, atol=1e-7
    )

    dv = np.zeros(3, dtype=np.float64) if dv_init is None else np.asarray(dv_init, dtype=np.float64).copy()
    # Clip initial guess to thruster limit
    dv_norm = float(np.linalg.norm(dv))
    if not np.all(np.isfinite(dv)):
        dv = np.zeros(3, dtype=np.float64)
    elif dv_norm > scenario.dv_max:
        dv = dv * (scenario.dv_max / dv_norm)

    best_dv = dv.copy()
    best_log_pc = 0.0

    for it in range(1, iter_cap + 1):
        mu_2d, cov_2d, B_sens, log_pc = _eval_bplane_and_sens(scenario, dv, ss1, cov_s1, fm)
        if it == 1 or (log_pc <= target_log10_pc and (best_log_pc > target_log10_pc or np.linalg.norm(dv) < np.linalg.norm(best_dv))):
            best_dv = dv.copy()
            best_log_pc = log_pc
        elif best_log_pc > target_log10_pc and log_pc < best_log_pc:
            best_dv = dv.copy()
            best_log_pc = log_pc

        # Early stopping if warm-start is already feasible and near-tight, or converged
        if it > 1 and log_pc <= target_log10_pc and abs(log_pc - target_log10_pc) <= tol_log_pc:
            return OptimizerResult(dv=dv, log10_pc_hat=log_pc, iterations=it, converged=True)
        if dv_init is not None and it == 1 and log_pc <= target_log10_pc:
            # Warm-start already satisfies the target!
            return OptimizerResult(dv=dv, log10_pc_hat=log_pc, iterations=1, converged=True)

        dv_next = _solve_mahalanobis_subproblem(
            mu_2d, cov_2d, B_sens, dv, scenario.hbr, target_log10_pc, scenario.dv_max
        )
        step = float(np.linalg.norm(dv_next - dv))
        dv = dv_next
        if step < tol_dv:
            # Verify final point
            _, _, _, final_lp = _eval_bplane_and_sens(scenario, dv, ss1, cov_s1, fm)
            if final_lp <= target_log10_pc:
                return OptimizerResult(dv=dv, log10_pc_hat=final_lp, iterations=it, converged=True)
            best_dv = dv.copy()
            best_log_pc = final_lp
            break

    # Final evaluation after last update
    res_final = evaluate_runtime_pc(scenario, dv, mode="j2_stm")
    if res_final.log10_pc_hat <= target_log10_pc:
        return OptimizerResult(dv=dv, log10_pc_hat=res_final.log10_pc_hat, iterations=iter_cap, converged=True)
    return OptimizerResult(
        dv=best_dv,
        log10_pc_hat=best_log_pc,
        iterations=iter_cap,
        converged=(best_log_pc <= target_log10_pc),
    )


def refine_candidate(
    scenario: ConjunctionScenario,
    dv_init: np.ndarray,
    iter_cap: int = 8,
    target_log10_pc: float | None = None,
) -> np.ndarray:
    """Stage B deterministic-cap refiner compatible with gate.cascade.decide()."""
    return solve_cam_recursive_poly(
        scenario, dv_init=dv_init, target_log10_pc=target_log10_pc, iter_cap=iter_cap
    ).dv
