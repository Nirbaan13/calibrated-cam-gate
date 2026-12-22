"""Base proposer protocol and scenario feature extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import numpy as np

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast, safe_log10_pc
from sim.constants import MU_EARTH, R_EARTH
from sim.covariance import propagate_covariance_numeric
from sim.propagators import ForceModel, rtn_matrix
from sim.scenarios import ConjunctionScenario


class CAMProposer(Protocol):
    """Proposer-agnostic interface: maps a ConjunctionScenario to a 3D ECI delta-v (m/s)."""

    name: str

    def propose(self, scenario: ConjunctionScenario) -> np.ndarray:
        ...


@dataclass(frozen=True)
class ScenarioFeatures:
    """Compact physics-informed feature vector + B-plane geometry for learned proposers."""

    x: np.ndarray               # 1D normalized feature vector (float32)
    Q0_eci_to_rtn: np.ndarray   # 3x3 ECI -> RTN rotation at burn epoch t_m = 0
    b0_2d: np.ndarray           # Unmaneuvered 2D B-plane miss vector (m)
    cov_2d: np.ndarray          # Combined 2D B-plane covariance (m^2)
    B_sens_rtn: np.ndarray      # 2x3 B-plane position sensitivity wrt RTN dv (m / (m/s))
    log10_pc0: float            # Unmaneuvered runtime log10 Pc


def extract_scenario_features(
    scenario: ConjunctionScenario,
    rtol: float = 1e-6,
    atol: float = 1e-7,
) -> ScenarioFeatures:
    """Extract frame-invariant RTN & B-plane features from a ConjunctionScenario.

    Using RTN-frame features makes the learned proposer rotation-invariant across RAAN/inc/argp,
    dramatically improving sample efficiency and generalization.
    """
    fm = ForceModel(use_j2=True, use_drag=True, density_mult=1.0)
    dt = scenario.t_tca_nom
    sp1, cov_p1, phi_p = propagate_covariance_numeric(
        scenario.state_p_t0, scenario.cov_p_t0, dt=dt, model=fm, t0=0.0, central=False, rtol=rtol, atol=atol
    )
    ss1, cov_s1, _ = propagate_covariance_numeric(
        scenario.state_s_t0, scenario.cov_s_t0, dt=dt, model=fm, t0=0.0, central=False, rtol=rtol, atol=atol
    )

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

    mu_2d, cov_2d, B = b_plane_projection(
        r_p_tca, sp1[3:], r_s_tca, ss1[3:], cov_p1[:3, :3], cov_s1[:3, :3]
    )
    pc0 = pc_2d_fast(mu_2d, cov_2d, scenario.hbr)
    log_pc0 = safe_log10_pc(pc0)

    # B-plane sensitivity wrt ECI dv -> rotate to primary RTN at t_m = 0
    Q0 = rtn_matrix(scenario.state_p_t0)
    # phi_p[:3, 3:] is d(r_p(t_tca)) / d(v_p(0)) in ECI
    B_sens_eci = B @ phi_p[:3, 3:]
    B_sens_rtn = B_sens_eci @ Q0.T  # 2x3: m per (m/s) of RTN burn

    r0 = float(np.linalg.norm(scenario.state_p_t0[:3]))
    alt_km = (r0 - R_EARTH) / 1e3
    period = 2.0 * np.pi * np.sqrt((r0**3) / MU_EARTH)
    lead_orbits = dt / period

    # Build compact, well-scaled feature vector (22 dims)
    # Scales: miss ~ 1e2 m, cov ~ 1e4 m^2, B_sens ~ 1e4 m/(m/s)
    feat = np.array(
        [
            mu_2d[0] / 500.0,
            mu_2d[1] / 500.0,
            np.sqrt(max(cov_2d[0, 0], 1e-6)) / 500.0,
            np.sqrt(max(cov_2d[1, 1], 1e-6)) / 500.0,
            cov_2d[0, 1] / (np.sqrt(max(cov_2d[0, 0] * cov_2d[1, 1], 1e-6)) + 1e-12),
            B_sens_rtn[0, 0] / 1e4,
            B_sens_rtn[0, 1] / 1e4,
            B_sens_rtn[0, 2] / 1e4,
            B_sens_rtn[1, 0] / 1e4,
            B_sens_rtn[1, 1] / 1e4,
            B_sens_rtn[1, 2] / 1e4,
            lead_orbits / 5.0,
            (alt_km - 600.0) / 200.0,
            float(np.linalg.norm(v_rel)) / 10e3,
            scenario.hbr / 20.0,
            scenario.dv_max,
            float(np.log10(scenario.p_lim)) + 4.0,
            np.clip(log_pc0, -15.0, 0.0) / 10.0,
            # Dominant Mahalanobis sensitivity vector (direction of steepest Pc drop)
            *(_mahalanobis_grad_features(mu_2d, cov_2d, B_sens_rtn)),
        ],
        dtype=np.float32,
    )
    return ScenarioFeatures(
        x=feat,
        Q0_eci_to_rtn=Q0,
        b0_2d=mu_2d,
        cov_2d=cov_2d,
        B_sens_rtn=B_sens_rtn,
        log10_pc0=log_pc0,
    )


def _mahalanobis_grad_features(mu_2d: np.ndarray, cov_2d: np.ndarray, B_sens_rtn: np.ndarray) -> np.ndarray:
    """Return 4 features: unit principal evasion direction in RTN (3) + log10 sensitivity norm (1)."""
    sinv = np.linalg.inv(cov_2d + 1e-6 * np.eye(2))
    # Quadratic form M = B_sens^T Sigma^-1 B_sens (3x3)
    M = B_sens_rtn.T @ sinv @ B_sens_rtn
    eigvals, eigvecs = np.linalg.eigh(M)
    v_dom = eigvecs[:, -1]  # eigenvector of max Mahalanobis gain per unit dv
    # Orient consistently with existing miss vector if non-zero
    g0 = B_sens_rtn.T @ (sinv @ mu_2d)
    if float(np.dot(v_dom, g0)) < 0.0:
        v_dom = -v_dom
    scale = float(np.log10(max(eigvals[-1], 1e-12))) / 6.0
    return np.array([v_dom[0], v_dom[1], v_dom[2], scale], dtype=np.float64)
