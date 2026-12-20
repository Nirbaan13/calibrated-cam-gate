"""Test T10: Deadline harness reports total latency covering every executed stage of the runtime path."""

from __future__ import annotations

import numpy as np
from gate.cascade import decide
from sim.scenarios import generate_leo_conjunction


def test_t10_deadline_harness_accounts_for_all_stages():
    rng = np.random.default_rng(99)
    sc = generate_leo_conjunction("t10_001", rng=rng, regime_id="R0", split="test")

    # Bad proposer returning 0 burn (likely rejected at A), dummy refiner returning 0 burn (rejected at B)
    def zero_proposer(s):
        return np.zeros(3, dtype=np.float64)

    def zero_refiner(s, c, cap):
        return np.zeros(3, dtype=np.float64)

    dec = decide(
        scenario=sc,
        proposer=zero_proposer,
        refiner=zero_refiner,
        lam_A=2.0,
        lam_B=2.0,
        lam_F=0.5,
        iter_cap=5,
        deadline_s=5.0,
        runtime_mode="j2_cw",
    )

    stage_sum = sum(dec.stage_latencies_s.values())
    assert dec.total_latency_s >= stage_sum * 0.99, (
        f"Total latency {dec.total_latency_s:.6f}s < sum of stages {stage_sum:.6f}s"
    )
    assert "proposer" in dec.stage_latencies_s
    assert "gate_A" in dec.stage_latencies_s
    assert dec.branch in ("accepted_A", "accepted_B", "fallback", "escalate")
    assert dec.dv.shape == (3,)
    assert np.all(np.isfinite(dec.dv))
