"""LEO conjunction scenario generator anchored to ESA Kelvins empirical statistics.

What is sampled directly from `experiments/configs/kelvins_stats.yaml` (ESA Kelvins, 12,991 LEO events):
  - Target (active spacecraft) RTN position stds: `t_sigma_r_m`, `t_sigma_t_m`, `t_sigma_n_m`
  - Chaser (debris/secondary) RTN position stds: `c_sigma_r_m`, `c_sigma_t_m`, `c_sigma_n_m`
  - Encounter relative speed `relative_speed_m_s` (used to set the crossing angle at TCA)

What ESA Kelvins CANNOT supply (modeled explicitly with documented assumptions):
  1. Executed maneuver outcomes and thruster faults (Kelvins contains unmaneuvered CDMs only).
  2. Full 6x6 velocity covariance blocks and position-velocity cross-correlations (velocity stds
     are scaled from position stds via orbital mean motion `n * sigma_pos`, with R-T correlation
     `rho_rt ~ Uniform(-0.35, 0.35)`).
  3. Actionable CAM miss-distance conditioning (raw Kelvins `miss_distance_m` has p50 = 13.5 km
     because it includes low-risk screening events; we sample close-approach miss distances
     proportional to combined B-plane uncertainty so nominal encounters require CAM screening).
  4. True unmodeled perturbation regimes (R1-R6) and spacecraft ballistic/SRP coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
import yaml

from sim.constants import MU_EARTH, R_EARTH
from sim.covariance import propagate_covariance_numeric
from sim.propagators import ForceModel, coe_to_rv, regime_force_model, rtn_matrix

DEFAULT_KELVINS_YAML = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "kelvins_stats.yaml"


@lru_cache(maxsize=4)
def load_kelvins_stats(path: Path | str = DEFAULT_KELVINS_YAML) -> dict:
    """Load empirical ESA Kelvins LEO quantiles from YAML."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Kelvins stats file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _sample_from_quantiles(q_dict: dict[str, float], rng: np.random.Generator, log_interp: bool = True) -> float:
    """Sample smoothly from empirical (p10, p25, p50, p75, p90) quantiles via piecewise interpolation."""
    probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float64)
    vals = np.array([q_dict["p10"], q_dict["p25"], q_dict["p50"], q_dict["p75"], q_dict["p90"]], dtype=np.float64)
    u = float(rng.uniform(0.10, 0.90))
    if log_interp and np.all(vals > 0.0):
        return float(np.exp(np.interp(u, probs, np.log(vals))))
    return float(np.interp(u, probs, vals))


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
    kelvins_anchored: bool = True


def _sample_kelvins_rtn_cov_at_tca(
    stats: dict,
    prefix: str,
    mean_motion: float,
    rng: np.random.Generator,
    max_pos_sigma_m: float = 1500.0,
) -> np.ndarray:
    """Sample a 6x6 RTN covariance at TCA using ESA Kelvins position quantiles (`t_` or `c_`)."""
    sig_r = min(_sample_from_quantiles(stats[f"{prefix}_sigma_r_m"], rng), max_pos_sigma_m)
    sig_t = min(_sample_from_quantiles(stats[f"{prefix}_sigma_t_m"], rng), max_pos_sigma_m)
    sig_n = min(_sample_from_quantiles(stats[f"{prefix}_sigma_n_m"], rng), max_pos_sigma_m)

    # Kelvins does not provide velocity covariances; scale physically via orbital mean motion n * sigma
    sig_vr = max(0.005, min(0.5, mean_motion * sig_r * float(rng.uniform(0.5, 1.5))))
    sig_vt = max(0.005, min(0.5, mean_motion * sig_t * float(rng.uniform(0.3, 1.0))))
    sig_vn = max(0.005, min(0.5, mean_motion * sig_n * float(rng.uniform(0.5, 1.5))))

    cov = np.diag([sig_r**2, sig_t**2, sig_n**2, sig_vr**2, sig_vt**2, sig_vn**2])
    rho_rt = float(rng.uniform(-0.35, 0.35))
    cov[0, 1] = cov[1, 0] = rho_rt * sig_r * sig_t
    return cov


def sample_regime_force_models(regime_id: str, seed: int) -> tuple[ForceModel, ForceModel]:
    """Deterministically sample primary/secondary ForceModels from an independent seed stream.

    Separating force-model sampling from geometry sampling guarantees that reconstructing
    a scenario from `(seed, regime_id)` always produces bitwise-identical force models.
    """
    fm_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A5A)
    return regime_force_model(regime_id, rng=fm_rng), regime_force_model(regime_id, rng=fm_rng)


def generate_leo_conjunction(
    scenario_id: str,
    rng: np.random.Generator,
    regime_id: str = "R0",
    split: str = "train",
    p_lim: float = 1e-4,
    dv_max: float = 1.0,
    kelvins_path: Path | str = DEFAULT_KELVINS_YAML,
    force_seed: int | None = None,
    lead_orbits_range: tuple[float, float] = (0.5, 5.0),
) -> ConjunctionScenario:
    """Generate an actionable LEO conjunction anchored to ESA Kelvins statistics."""
    stats = load_kelvins_stats(kelvins_path)

    # 1. Sample primary orbit at TCA (LEO 400-800 km, e in [0, 0.02] per locked spec)
    alt = float(rng.uniform(400e3, 800e3))
    a_p = R_EARTH + alt
    e_p = float(rng.uniform(0.0, 0.02))
    inc_p = float(np.deg2rad(rng.uniform(35.0, 98.0)))
    raan_p = float(rng.uniform(0.0, 2.0 * np.pi))
    argp_p = float(rng.uniform(0.0, 2.0 * np.pi))
    nu_p = float(rng.uniform(0.0, 2.0 * np.pi))
    state_p_tca = coe_to_rv(a_p, e_p, inc_p, raan_p, argp_p, nu_p)
    mean_motion = float(np.sqrt(MU_EARTH / (a_p**3)))

    # 2. Sample crossing angle from ESA Kelvins empirical relative speed distribution
    r_p = state_p_tca[:3]
    v_p = state_p_tca[3:]
    v_p_norm = float(np.linalg.norm(v_p))
    Q_p = rtn_matrix(state_p_tca)  # rows: R, T, N

    v_rel_target = _sample_from_quantiles(stats["relative_speed_m_s"], rng, log_interp=False)
    sin_half = float(np.clip(v_rel_target / (2.0 * v_p_norm), 0.15, 0.985))
    cross_angle = 2.0 * float(np.arcsin(sin_half))
    if rng.random() < 0.5:
        cross_angle = -cross_angle
    v_s_rtn = v_p_norm * np.array([
        float(rng.uniform(-0.02, 0.02)),
        np.cos(cross_angle),
        np.sin(cross_angle),
    ])
    v_s = Q_p.T @ v_s_rtn

    # 3. Sample target & chaser covariances at TCA directly from ESA Kelvins quantiles
    # Construct temporary secondary state for RTN rotation
    v_rel = v_p - v_s
    e_v = v_rel / np.linalg.norm(v_rel)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e_v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(e_v, ref)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(e_v, b1)

    cov_p_rtn = _sample_kelvins_rtn_cov_at_tca(stats, "t", mean_motion, rng)
    cov_s_rtn = _sample_kelvins_rtn_cov_at_tca(stats, "c", mean_motion, rng)

    # Actionable close-approach miss distance scaled to combined uncertainty (0.1 to 1.8 sigma)
    comb_sig = float(np.sqrt(np.trace(cov_p_rtn[:3, :3] + cov_s_rtn[:3, :3]) / 3.0))
    miss_mag = float(np.clip(rng.uniform(0.1, 1.8) * comb_sig, 10.0, 400.0))
    miss_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    r_s = r_p - miss_mag * (np.cos(miss_ang) * b1 + np.sin(miss_ang) * b2)
    state_s_tca = np.concatenate([r_s, v_s])

    Q_s = rtn_matrix(state_s_tca)
    Tp = np.zeros((6, 6), dtype=np.float64)
    Tp[:3, :3] = Q_p
    Tp[3:, 3:] = Q_p
    Ts = np.zeros((6, 6), dtype=np.float64)
    Ts[:3, :3] = Q_s
    Ts[3:, 3:] = Q_s

    cov_p_tca = Tp.T @ cov_p_rtn @ Tp
    cov_s_tca = Ts.T @ cov_s_rtn @ Ts

    # 4. Back-propagate from TCA to burn epoch t_m = 0 under nominal R0
    period = 2.0 * np.pi / mean_motion
    lead_orbits = float(rng.uniform(lead_orbits_range[0], lead_orbits_range[1]))
    t_tca_nom = lead_orbits * period

    nom_model = ForceModel(use_j2=True, use_drag=True, density_mult=1.0)
    state_p_t0, cov_p_t0, _ = propagate_covariance_numeric(
        state_p_tca, cov_p_tca, dt=-t_tca_nom, model=nom_model, t0=t_tca_nom
    )
    state_s_t0, cov_s_t0, _ = propagate_covariance_numeric(
        state_s_tca, cov_s_tca, dt=-t_tca_nom, model=nom_model, t0=t_tca_nom
    )

    # 5. Sample true reference force models from independent stream when force_seed is provided
    if force_seed is not None:
        fm_p, fm_s = sample_regime_force_models(regime_id, force_seed)
    else:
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
        kelvins_anchored=True,
    )
