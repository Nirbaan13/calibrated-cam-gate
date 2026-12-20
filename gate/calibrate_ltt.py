"""Learn-then-Test (LTT) binomial calibration for conditional (selective) risk.

Controls conditional risk with high probability (1 - delta):
    P(R_sel(lam_hat) <= alpha) >= 1 - delta
where R_sel(lam) = P(U = 1 | accept at lam).

References:
    - Angelopoulos, Bates, Candes, Jordan, Lei, "Learn then Test", arXiv:2110.01052.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def ltt_binomial_lambda(
    phat: np.ndarray,
    unsafe: np.ndarray,
    alpha: float,
    delta: float,
    grid: np.ndarray,
    log_plim: float = -4.0,
) -> float | None:
    """Return the smallest margin lam on `grid` certified via exact binomial + Bonferroni.

    For each lam, let m = #accepted and k = #(accepted & unsafe). Under H0: r > alpha,
    p(lam) = P(Binomial(m, alpha) <= k). Using Bonferroni level delta / K over K grid points,
    any lam with p(lam) <= delta / K is certified with family-wise error <= delta.
    """
    phat = np.asarray(phat, dtype=np.float64)
    unsafe = np.asarray(unsafe, dtype=np.int64)
    grid = np.asarray(grid, dtype=np.float64)
    K = len(grid)
    if K == 0 or len(phat) == 0:
        return None
    threshold = delta / K
    for lam in grid:
        accepted = (phat + lam) <= log_plim
        m = int(accepted.sum())
        if m == 0:
            continue
        k = int(unsafe[accepted].sum())
        p_val = float(stats.binom.cdf(k, m, alpha))
        if p_val <= threshold:
            return float(lam)
    return None


def zero_failure_sample_size(alpha: float, delta: float = 0.05, num_grid: int = 1) -> int:
    """Exact minimum accepted calibration samples needed for zero-failure certification."""
    return int(np.ceil(np.log(delta / num_grid) / np.log(1.0 - alpha)))
