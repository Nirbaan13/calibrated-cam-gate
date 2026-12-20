"""Conformal Risk Control (CRC) calibration for CAM acceptance gates.

Controls expected joint risk:
    R_joint(lam) = P(accept at lam AND U = 1) <= alpha

References:
    - Angelopoulos et al., "Conformal Risk Control", ICLR 2024 (arXiv:2208.02814).
    - Tibshirani et al., "Conformal Prediction Under Covariate Shift", NeurIPS 2019.
"""

from __future__ import annotations

import numpy as np


def default_lambda_grid(lam_max: float = 4.0, num: int = 401) -> np.ndarray:
    """Return an ascending grid of safety margins lambda in decades."""
    return np.linspace(0.0, lam_max, num)


def joint_loss_matrix(
    phat: np.ndarray,
    unsafe: np.ndarray,
    lams: np.ndarray,
    log_plim: float = -4.0,
) -> np.ndarray:
    """Compute binary joint loss L_i(lam) = 1[phat_i + lam <= log_plim and U_i == 1].

    L_i(lam) is bounded in [0, 1] and non-increasing in lam.
    """
    phat = np.asarray(phat, dtype=np.float64)
    unsafe = np.asarray(unsafe, dtype=np.int64)
    lams = np.asarray(lams, dtype=np.float64)
    accepted = (phat[:, None] + lams[None, :]) <= log_plim
    return (accepted & (unsafe[:, None] == 1)).astype(np.float64)


def crc_lambda(
    phat: np.ndarray,
    unsafe: np.ndarray,
    alpha: float,
    lams: np.ndarray | None = None,
    log_plim: float = -4.0,
) -> float:
    """Select the smallest safety margin lam controlling expected joint risk at alpha.

    Uses the finite-sample CRC correction:
        (n / (n + 1)) * R_hat(lam) + 1 / (n + 1) <= alpha

    Requires n >= 1 / alpha - 1; otherwise returns np.inf (reject all).
    """
    phat = np.asarray(phat, dtype=np.float64)
    unsafe = np.asarray(unsafe, dtype=np.int64)
    if lams is None:
        lams = default_lambda_grid()
    n = len(phat)
    if n == 0:
        return float(np.inf)
    r_hat = joint_loss_matrix(phat, unsafe, lams, log_plim=log_plim).mean(axis=0)
    adjusted = (n / (n + 1.0)) * r_hat + 1.0 / (n + 1.0)
    ok = adjusted <= alpha
    return float(lams[int(np.argmax(ok))]) if np.any(ok) else float(np.inf)


def weighted_crc_lambda(
    phat: np.ndarray,
    unsafe: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    lams: np.ndarray | None = None,
    log_plim: float = -4.0,
    w_max: float | None = None,
) -> float:
    """Covariate-shift weighted Conformal Risk Control.

    Uses importance weights w_i = p_test(x_i) / p_cal(x_i) and worst-case
    test-point weight w_max (defaults to max(weights)):
        (sum_i w_i L_i(lam) + w_max) / (sum_i w_i + w_max) <= alpha
    """
    phat = np.asarray(phat, dtype=np.float64)
    unsafe = np.asarray(unsafe, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if lams is None:
        lams = default_lambda_grid()
    if len(phat) == 0 or np.sum(weights) <= 0.0:
        return float(np.inf)
    if w_max is None:
        w_max = float(np.max(weights))
    L = joint_loss_matrix(phat, unsafe, lams, log_plim=log_plim)
    denom = float(np.sum(weights)) + w_max
    adjusted = (weights @ L + w_max) / denom
    ok = adjusted <= alpha
    return float(lams[int(np.argmax(ok))]) if np.any(ok) else float(np.inf)


def evaluate_gate(
    phat: np.ndarray,
    unsafe: np.ndarray,
    lam: float,
    log_plim: float = -4.0,
) -> dict[str, float]:
    """Compute joint risk, conditional (selective) risk, accept rate, and false rejection."""
    phat = np.asarray(phat, dtype=np.float64)
    unsafe = np.asarray(unsafe, dtype=np.int64)
    accepted = (phat + lam) <= log_plim
    n = len(phat)
    m = int(accepted.sum())
    k = int(unsafe[accepted].sum()) if m > 0 else 0
    safe_mask = unsafe == 0
    n_safe = int(safe_mask.sum())
    safe_accepted = int((accepted & safe_mask).sum())
    return {
        "n": float(n),
        "accepted": float(m),
        "accepted_unsafe": float(k),
        "accept_rate": m / n if n > 0 else 0.0,
        "joint_risk": k / n if n > 0 else 0.0,
        "conditional_risk": k / m if m > 0 else 0.0,
        "safe_accept_rate": safe_accepted / n_safe if n_safe > 0 else 0.0,
        "false_rejection_rate": 1.0 - (safe_accepted / n_safe) if n_safe > 0 else 0.0,
    }
