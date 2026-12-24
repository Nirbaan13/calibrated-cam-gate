"""Onboard-observable shift indicators replacing oracle regime labels.

A spacecraft does NOT know its regime label (R0-R6) at runtime, but it DOES observe:
  1. Static CDM observables (altitude, miss distance, covariance trace, relative speed, t_tca)
  2. Onboard orbit-determination (OD) vs. nominal-J2 propagation residual over the
     preceding orbit (e.g., 1 orbital period ~5400 s prior to t0), measured via onboard
     GNSS with realistic 5 m 1-sigma position noise.

The 1-orbit J2-vs-GNSS residual (radial, along-track, cross-track, and specific orbital
energy drift) directly senses atmospheric drag / solar-storm density shifts (R2/R4/R5/R6)
and unmodelled gravity harmonics (R1) without any oracle regime information.
"""

from __future__ import annotations

import numpy as np

from sim.propagators import ForceModel, propagate, rtn_matrix, specific_energy
from sim.scenarios import ConjunctionScenario


def extract_onboard_shift_features(
    scenario: ConjunctionScenario,
    obs_horizon_s: float = 5400.0,
    gnss_sigma_m: float = 5.0,
    seed: int = 0,
) -> np.ndarray:
    """Compute 6D onboard-observable shift feature vector (zero oracle regime info).

    Simulates an onboard navigation filter comparing a 1-orbit propagation under the
    nominal onboard J2 model against actual GNSS-observed state evolution under the
    true orbital environment:
      [0] log10(|dr_R| + 1e-3)   : radial OD residual (m)
      [1] log10(|dr_T| + 1e-3)   : along-track OD residual (m) — primary drag/storm sensor
      [2] log10(|dr_N| + 1e-3)   : cross-track OD residual (m)
      [3] log10(||dr|| + 1e-3)   : total 3D position residual (m)
      [4] sign(dE) * log10(|dE| + 1e-6) : signed specific energy drift (J/kg) — drag < 0
      [5] alt_km / 1000.0        : primary altitude (km / 1000)
    """
    # Strictly causal 1-orbit lookback [t0 - obs_horizon_s, t0]:
    # Reconstruct the true state 1 orbit prior to burn decision epoch t0, propagate it
    # forward to t0 under the onboard nominal J2 model, and compare against the noisy
    # GNSS-observed state at t0 (zero future information beyond t0).
    fm_nom = ForceModel(use_j2=True, use_higher_gravity=False, use_drag=False, use_srp=False)
    x_true_past = propagate(scenario.state_p_t0, -obs_horizon_s, scenario.force_model_p)
    x_nom_at_t0 = propagate(x_true_past, obs_horizon_s, fm_nom)

    # Add realistic onboard GNSS measurement noise (5 m 1-sigma pos, 0.01 m/s vel) at t0
    rng = np.random.default_rng(seed)
    gnss_noise_r = rng.normal(0.0, gnss_sigma_m, size=3)
    gnss_noise_v = rng.normal(0.0, 0.01, size=3)
    x_obs = scenario.state_p_t0.copy()
    x_obs[:3] += gnss_noise_r
    x_obs[3:] += gnss_noise_v

    Q = rtn_matrix(x_nom_at_t0)
    dr_rtn = Q @ (x_obs[:3] - x_nom_at_t0[:3])
    dr_norm = float(np.linalg.norm(dr_rtn))

    e_nom = specific_energy(x_nom_at_t0)
    e_obs = specific_energy(x_obs)
    dE = float(e_obs - e_nom)
    signed_log_dE = float(np.sign(dE) * np.log10(abs(dE) + 1e-6))

    alt_km = (float(np.linalg.norm(scenario.state_p_t0[:3])) - 6378137.0) / 1e3
    return np.array(
        [
            np.log10(abs(dr_rtn[0]) + 1e-3),
            np.log10(abs(dr_rtn[1]) + 1e-3),
            np.log10(abs(dr_rtn[2]) + 1e-3),
            np.log10(dr_norm + 1e-3),
            signed_log_dE,
            alt_km / 1000.0,
        ],
        dtype=np.float64,
    )


class OnboardShiftDetector:
    """Standardized Mahalanobis shift score calibrated solely on nominal R0 telemetry."""

    def __init__(self, mean: np.ndarray, inv_cov: np.ndarray, threshold_95: float, threshold_99: float):
        self.mean = mean
        self.inv_cov = inv_cov
        self.threshold_95 = threshold_95
        self.threshold_99 = threshold_99

    @classmethod
    def fit(cls, Z_r0: np.ndarray, reg: float = 1e-3) -> "OnboardShiftDetector":
        mean = Z_r0.mean(axis=0)
        centered = Z_r0 - mean
        cov = (centered.T @ centered) / max(len(Z_r0) - 1, 1) + reg * np.eye(Z_r0.shape[1])
        inv_cov = np.linalg.inv(cov)
        scores = np.sqrt(np.einsum("ij,jk,ik->i", centered, inv_cov, centered))
        return cls(
            mean=mean,
            inv_cov=inv_cov,
            threshold_95=float(np.quantile(scores, 0.95)),
            threshold_99=float(np.quantile(scores, 0.99)),
        )

    def score(self, Z: np.ndarray) -> np.ndarray:
        centered = Z - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", centered, self.inv_cov, centered))

    def detect_shift(self, Z: np.ndarray, level: str = "99") -> np.ndarray:
        thr = self.threshold_99 if level == "99" else self.threshold_95
        return self.score(Z) > thr
