"""Test T6: Conformal Risk Control (CRC) on the synthetic toy model (Section 3.6 & Appendix A)."""

from __future__ import annotations

import numpy as np
from gate.calibrate_crc import crc_lambda, default_lambda_grid, evaluate_gate


def _sample_toy(rng: np.random.Generator, n: int, extra_optimism: float = 0.0):
    """Heavy-tailed optimistic runtime evaluator toy model."""
    # True log10 Pc* centered around -4.5 with spread across safe/unsafe boundary (-4.0)
    log_pc_true = rng.normal(-4.6, 1.1, size=n)
    # Evaluator residual e = log10 Pc* - phat: optimistic bias + heavy right tail
    err = 0.35 + extra_optimism + 0.35 * rng.standard_t(df=4, size=n)
    phat = log_pc_true - err
    unsafe = (log_pc_true > -4.0).astype(np.int64)
    return phat, unsafe


def test_t06_crc_nominal_control():
    """Mean joint risk over 400 repeats must be <= alpha (0.01) with finite-sample correction."""
    rng = np.random.default_rng(42)
    alpha = 0.01
    n_cal = 500
    n_test = 2000
    repeats = 400
    lams = default_lambda_grid(4.0, 401)

    joint_risks = []
    cond_risks = []
    accept_rates = []
    above_alpha = 0

    for _ in range(repeats):
        phat_cal, u_cal = _sample_toy(rng, n_cal)
        lam = crc_lambda(phat_cal, u_cal, alpha=alpha, lams=lams)
        phat_te, u_te = _sample_toy(rng, n_test)
        metrics = evaluate_gate(phat_te, u_te, lam)
        joint_risks.append(metrics["joint_risk"])
        cond_risks.append(metrics["conditional_risk"])
        accept_rates.append(metrics["accept_rate"])
        if metrics["joint_risk"] > alpha:
            above_alpha += 1

    mean_joint = float(np.mean(joint_risks))
    mean_cond = float(np.mean(cond_risks))
    mean_acc = float(np.mean(accept_rates))
    frac_above = above_alpha / repeats

    # CRC guarantees E[R_joint] <= alpha (allow tiny MC sampling tolerance ~5e-4)
    assert mean_joint <= alpha + 5e-4, f"Mean joint risk {mean_joint:.5f} exceeded alpha={alpha}"
    assert mean_acc > 0.25, f"Accept rate too low: {mean_acc:.3f}"
    # Sanity check: conditional risk is strictly higher than joint risk when accept_rate < 1
    assert mean_cond > mean_joint
    # Individual calibration sets fluctuate around alpha (Section 2.2)
    assert 0.15 < frac_above < 0.70


def test_t06_crc_small_n_rejects_all():
    """With n = 50 and alpha = 0.01, n < 1/alpha - 1 so CRC must return inf (reject all)."""
    rng = np.random.default_rng(7)
    phat, u = _sample_toy(rng, 50)
    lam = crc_lambda(phat, u, alpha=0.01)
    assert np.isinf(lam)


def test_t06_crc_shift_breaks_guarantee():
    """Adding +0.6 decade extra evaluator optimism at test time must violate alpha."""
    rng = np.random.default_rng(123)
    alpha = 0.01
    phat_cal, u_cal = _sample_toy(rng, 2000, extra_optimism=0.0)
    lam = crc_lambda(phat_cal, u_cal, alpha=alpha)
    phat_shift, u_shift = _sample_toy(rng, 20000, extra_optimism=0.6)
    metrics = evaluate_gate(phat_shift, u_shift, lam)
    assert metrics["joint_risk"] > 2.0 * alpha, (
        f"Expected shift violation > 2*alpha, got {metrics['joint_risk']:.5f}"
    )
