"""LEO conjunction scenario generator (400-800 km, impulsive single-encounter)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.constants import DEFAULT_HBR, MU_EARTH, R_EARTH
from sim.covariance import propagate_covariance_numeric
from sim.propagators import ForceModel, coe_to_rv, regime_force_model, rtn_matrix


@dataclass(frozen=True)
class ConjunctionScenario:
    """Complete definition of a single LEO conjunction scenario at burn epoch t_m = 0."""

    scenario_id: str
    split: str
    regime_id: str
    state_p_t0: np.ndarray      # Primary 6D ECI state at t_m = 0 (m, m/s)
    state_s_t0: np.ndarray      # Secondary 6D ECI state at t_m = 0 (m, m/s)
    cov_p_t0: np.ndarray        # Primary 6x6 ECI covariance at t_m = 0
    cov_s_t0: np.ndarray        # Secondary 6x6 ECI covariance at t_m = 0
    t_tca_nom: float            # Nominal time from burn t_m = 0 to TCA (s)
    hbr: float                  # Combined hard-body radius (m)
    dv_max: float               # Max impulsive delta-v magnitude (m/s)
    p_lim: float                # Collision probability limit (e.g., 1e-4)
    force_model_p: ForceModel   # True reference force model for primary
    force_model_s: ForceModel   # True reference force model for secondary


def _sample_rtn_cov_at_tca(rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Sample a realistic 6x6 RTN covariance at TCA (informed by LEO CDM scales)."""
    sig_r = scale * float(rng.uniform(15.0, 60.0))
    sig_t = scale * float(rng.uniform(80.0, 400.0))
    sig_n = scale * float(rng.uniform(25.0, 120.0))
    # Velocity uncertainties (m/s)
    sig_vr = scale * float(rng.uniform(0.01, 0.06))
    sig_vt = scale * float(rng.uniform(0.02, 0.10))
    sig_vn = scale * float(rng.uniform(0.01, 0.06))

    cov = np.diag([sig_r**2, sig_t**2, sig_n**2, sig_vr**2, sig_vt**2, sig_vn**2])
    # Add modest R-T correlation typical of LEO orbit determination
    rho_rt = float(rng.uniform(-0.35, 0.35))
    cov[0, 1] = cov[1, 0] = rho_rt * sig_r * sig_t
    return cov


def generate_leo_conjunction(
    scenario_id: str,
    rng: np.random.Generator,
    regime_id: str = "R0",
    split: str = "train",
    p_lim: float = 1e-4,
    dv_max: float = 1.0,
) -> ConjunctionScenario:
    """Generate a realistic high-risk LEO conjunction by sampling at TCA and back-propagating to t_m."""
    # 1. Sample primary orbit at TCA (LEO 400-800 km)
    alt = float(rng.uniform(400e3, 800e3))
    a_p = R_EARTH + alt
    e_p = float(rng.uniform(0.0, 0.015))
    inc_p = float(np.deg2rad(rng.uniform(35.0, 98.0)))
    raan_p = float(rng.uniform(0.0, 2.0 * np.pi))
    argp_p = float(rng.uniform(0.0, 2.0 * np.pi))
    nu_p = float(rng.uniform(0.0, 2.0 * np.pi))
    state_p_tca = coe_to_rv(a_p, e_p, inc_p, raan_p, argp_p, nu_p)

    # 2. Construct crossing secondary orbit at TCA with realistic miss distance in B-plane
    r_p = state_p_tca[:3]
    v_p = state_p_tca[3:]
    v_p_norm = float(np.linalg.norm(v_p))
    Q_p = rtn_matrix(state_p_tca)  # rows: R, T, N

    # Crossing angle in the local horizontal (T-N) plane: 25 to 155 deg
    cross_angle = float(np.deg2rad(rng.uniform(25.0, 155.0)))
    if rng.random() < 0.5:
        cross_angle = -cross_angle
    v_s_rtn = v_p_norm * np.array([
        float(rng.uniform(-0.02, 0.02)),
        np.cos(cross_angle),
        np.sin(cross_angle),
    ])
    v_s = Q_p.T @ v_s_rtn

    # Miss vector orthogonal to v_rel so t_tca_nom is an exact nominal TCA
    v_rel = v_p - v_s
    e_v = v_rel / np.linalg.norm(v_rel)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e_v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(e_v, ref)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(e_v, b1)
    miss_mag = float(rng.uniform(10.0, 250.0))
    miss_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    r_s = r_p - miss_mag * (np.cos(miss_ang) * b1 + np.sin(miss_ang) * b2)
    state_s_tca = np.concatenate([r_s, v_s])

    # 3. Sample covariances at TCA and rotate RTN -> ECI
    Q_s = rtn_matrix(state_s_tca)
    Tp = np.zeros((6, 6), dtype=np.float64)
    Tp[:3, :3] = Q_p
    Tp[3:, 3:] = Q_p
    Ts = np.zeros((6, 6), dtype=np.float64)
    Ts[:3, :3] = Q_s
    Ts[3:, 3:] = Q_s

    cov_p_tca = Tp.T @ _sample_rtn_cov_at_tca(rng, scale=0.8) @ Tp
    cov_s_tca = Ts.T @ _sample_rtn_cov_at_tca(rng, scale=1.2) @ Ts

    # 4. Choose lead time (0.5 to 5.0 orbits before TCA) and back-propagate under nominal R0
    period = 2.0 * np.pi * np.sqrt(a_p**3 / MU_EARTH)
    lead_orbits = float(rng.uniform(0.5, 4.5))
    t_tca_nom = lead_orbits * period

    nom_model = ForceModel(use_j2=True, use_drag=True, density_mult=1.0)
    state_p_t0, cov_p_t0, _ = propagate_covariance_numeric(
        state_p_tca, cov_p_tca, dt=-t_tca_nom, model=nom_model, t0=t_tca_nom
    )
    state_s_t0, cov_s_t0, _ = propagate_covariance_numeric(
        state_s_tca, cov_s_tca, dt=-t_tca_nom, model=nom_model, t0=t_tca_nom
    )

    # 5. Sample true reference force models from the requested regime
    fm_p = regime_force_model(regime_id, rng=rng)
    fm_s = regime_force_model(regime_id, rng=rng)
    hbr = float(rng.uniform(10.0, 30.0))

    return ConjunctionScenario(
        scenario_id=scenario_id,
        split=split,
        regime_id=regime_id,
        state_p_t0=state_p_t0,
        state_s_t0=state_s_t0,
        cov_p_t0=cov_p_t0,
        cov_s_t0=cov_s_t0,
        t_tca_nom=t_tca_nom,
        hbr=hbr,
        dv_max=dv_max,
        p_lim=p_lim,
        force_model_p=fm_p,
        force_model_s=fm_s,
    )
