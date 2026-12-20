"""Test T7: Learn-then-Test (LTT) binomial selective-risk test on the toy model (Section 3.7)."""

from __future__ import annotations

import numpy as np
from gate.calibrate_crc import evaluate_gate
from gate.calibrate_ltt import ltt_binomial_lambda, zero_failure_sample_size


def _sample_toy(rng: np.random.Generator, n: int):
    log_pc_true = rng.normal(-4.8, 1.1, size=n)
    err = 0.35 + 0.30 * rng.standard_t(df=4, size=n)
    phat = log_pc_true - err
    unsafe = (log_pc_true > -4.0).astype(np.int64)
    return phat, unsafe


def test_t07_zero_failure_sample_sizes():
    """Verify exact binomial zero-failure sample sizes from Appendix B."""
    assert zero_failure_sample_size(1e-2, delta=0.05, num_grid=1) == 299
    assert zero_failure_sample_size(1e-3, delta=0.05, num_grid=1) == 2995
    assert zero_failure_sample_size(1e-4, delta=0.05, num_grid=1) == 29956
    assert zero_failure_sample_size(1e-2, delta=0.05, num_grid=40) == 666


def test_t07_ltt_binomial_selective_risk():
    """Violation rate among certified runs must stay within delta (0.1) over 400 repeats."""
    rng = np.random.default_rng(2026)
    alpha = 0.01
    delta = 0.1
    grid = np.linspace(0.0, 4.0, 40)
    n_cal = 2000
    n_test = 10000
    repeats = 400

    # Large shared test pool to evaluate true conditional risk accurately for each certified lam
    phat_eval, u_eval = _sample_toy(rng, n_test * 5)

    certified = 0
    violated = 0
    for _ in range(repeats):
        phat_cal, u_cal = _sample_toy(rng, n_cal)
        lam = ltt_binomial_lambda(phat_cal, u_cal, alpha=alpha, delta=delta, grid=grid)
        if lam is not None:
            certified += 1
            metrics = evaluate_gate(phat_eval, u_eval, lam)
            if metrics["conditional_risk"] > alpha:
                violated += 1

    assert certified > 50, f"Too few certified runs: {certified}"
    # With Bonferroni, violation rate should be well below delta
    assert violated <= max(5, int(np.ceil(delta * repeats))), (
        f"Violated {violated} of {certified} certified runs (delta={delta})"
    )
