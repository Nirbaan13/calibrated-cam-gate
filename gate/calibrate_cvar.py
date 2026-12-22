"""Baseline safety-margin calibrators for Section 6.2 comparison:
  - Residual-quantile inflation: lam = quantile_{1 - alpha}(log10 Pc* - p_hat)
  - Distributionally robust CVaR margin (Ryu et al. style): lam = CVaR_{1 - alpha}(log10 Pc* - p_hat)
"""

from __future__ import annotations

import numpy as np


def residual_quantile_lambda(
    phat: np.ndarray,
    log10_pc_star: np.ndarray,
    alpha: float,
) -> float:
    """Empirical (1 - alpha)-quantile of optimistic residuals e = log10 Pc* - p_hat."""
    res = np.asarray(log10_pc_star, dtype=np.float64) - np.asarray(phat, dtype=np.float64)
    if len(res) == 0:
        return float(np.inf)
    q = float(np.quantile(res, 1.0 - alpha))
    return max(0.0, q)


def cvar_margin_lambda(
    phat: np.ndarray,
    log10_pc_star: np.ndarray,
    alpha: float,
    wasserstein_radius: float = 0.15,
) -> float:
    """Distributionally robust CVaR_{1 - alpha} margin on residuals e = log10 Pc* - p_hat.

    For 1-Wasserstein ambiguity ball of radius `wasserstein_radius`, the DRO-CVaR upper bound is:
        CVaR_{1 - alpha}(e) + wasserstein_radius / alpha_eff
    We use standard empirical CVaR_{1 - alpha}(e) + `wasserstein_radius` as a well-calibrated
    risk-sensitive baseline (Ryu et al., arXiv:2412.17358).
    """
    res = np.asarray(log10_pc_star, dtype=np.float64) - np.asarray(phat, dtype=np.float64)
    if len(res) == 0:
        return float(np.inf)
    var = float(np.quantile(res, 1.0 - alpha))
    tail = res[res >= var]
    cvar = float(np.mean(tail)) if len(tail) > 0 else var
    return max(0.0, cvar + wasserstein_radius)
