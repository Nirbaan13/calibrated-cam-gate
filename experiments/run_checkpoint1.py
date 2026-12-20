"""Checkpoint 1: Evaluator gap diagnostic and stop-rule verification (Phase 2).

Measures:
  1. Runtime per scenario for reference Pc* vs cheap runtime evaluator p_hat
  2. Residual e = log10 Pc* - p_hat distribution across R0 (nominal) and R5 (shifted)
  3. Calibrated CRC margin lambda at alpha = 0.01 and safe-maneuver accept rate
     (Stop rule: must accept >= 50% of truly safe maneuvers at alpha = 0.01)
"""

from __future__ import annotations

import time
import numpy as np

from evaluators.reference_pc import evaluate_reference_pc
from evaluators.runtime_pc import evaluate_runtime_pc
from gate.calibrate_crc import crc_lambda, default_lambda_grid, evaluate_gate
from proposers.analytic import propose_analytic_tangential
from sim.faults import FaultEnvelope, FaultDraw, sample_fault
from sim.scenarios import generate_leo_conjunction


def run_checkpoint1(
    n_cal: int = 300,
    n_test: int = 300,
    regime_id: str = "R0",
    runtime_mode: str = "j2_cw",
    with_faults: bool = True,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    envelope = FaultEnvelope(
        # Moderate realistic LEO thruster envelope for Checkpoint 1 check
        scale_min=0.85,
        scale_max=1.15,
        pointing_deg_min=0.5,
        pointing_deg_max=5.0,
        delay_s_min=0.0,
        delay_s_max=60.0,
        missed_burn_prob=0.005,
        cov_scale_min=0.7,
        cov_scale_max=1.8,
    )

    n_total = n_cal + n_test
    phats = np.empty(n_total, dtype=np.float64)
    pstars = np.empty(n_total, dtype=np.float64)
    unsafes = np.empty(n_total, dtype=np.int64)

    t_ref_total = 0.0
    t_run_total = 0.0

    for i in range(n_total):
        sc = generate_leo_conjunction(
            scenario_id=f"{regime_id}_{i:05d}",
            rng=rng,
            regime_id=regime_id,
            split="cal" if i < n_cal else "test",
        )
        # Generate a realistic mix of candidate burns (slightly under- to over-sized)
        target = float(rng.uniform(-7.0, -3.5))
        dv = propose_analytic_tangential(sc, target_log10_pc=target, mode="j2_drag_cw")
        fault = sample_fault(envelope, rng) if with_faults else FaultDraw.zero()

        t0 = time.perf_counter()
        res_run = evaluate_runtime_pc(sc, dv, mode=runtime_mode)
        t_run_total += time.perf_counter() - t0

        t0 = time.perf_counter()
        res_ref = evaluate_reference_pc(sc, dv, fault=fault)
        t_ref_total += time.perf_counter() - t0

        phats[i] = res_run.log10_pc_hat
        pstars[i] = res_ref.log10_pc
        unsafes[i] = res_ref.unsafe

    residuals = pstars - phats
    lams = default_lambda_grid(6.0, 601)
    lam_hat = crc_lambda(phats[:n_cal], unsafes[:n_cal], alpha=0.01, lams=lams)
    metrics_cal = evaluate_gate(phats[:n_cal], unsafes[:n_cal], lam_hat)
    metrics_test = evaluate_gate(phats[n_cal:], unsafes[n_cal:], lam_hat)
    metrics_naive = evaluate_gate(phats[n_cal:], unsafes[n_cal:], 0.0)

    out = {
        "regime": regime_id,
        "mode": runtime_mode,
        "with_faults": with_faults,
        "ms_per_runtime_eval": 1e3 * t_run_total / n_total,
        "ms_per_reference_eval": 1e3 * t_ref_total / n_total,
        "residual_median": float(np.median(residuals)),
        "residual_p95": float(np.percentile(residuals, 95)),
        "residual_p99": float(np.percentile(residuals, 99)),
        "crc_lambda_alpha_001": lam_hat,
        "test_joint_risk_crc": metrics_test["joint_risk"],
        "test_cond_risk_crc": metrics_test["conditional_risk"],
        "test_safe_accept_rate_crc": metrics_test["safe_accept_rate"],
        "test_joint_risk_naive": metrics_naive["joint_risk"],
        "test_safe_accept_rate_naive": metrics_naive["safe_accept_rate"],
        "cal_unsafe_frac": float(unsafes[:n_cal].mean()),
    }
    return out


if __name__ == "__main__":
    print("=== Checkpoint 1 Diagnostic (R0, n_cal=300, n_test=300) ===")
    for mode in ("j2_cw", "j2_drag_cw"):
        for wf in (False, True):
            res = run_checkpoint1(n_cal=300, n_test=300, regime_id="R0", runtime_mode=mode, with_faults=wf)
            print(
                f"mode={mode:10s} faults={str(wf):5s} | "
                f"run={res['ms_per_runtime_eval']:.2f}ms ref={res['ms_per_reference_eval']:.1f}ms | "
                f"res_med={res['residual_median']:+.3f} p95={res['residual_p95']:+.3f} p99={res['residual_p99']:+.3f} | "
                f"lam={res['crc_lambda_alpha_001']:.2f} | "
                f"CRC joint={res['test_joint_risk_crc']:.4f} safe_acc={res['test_safe_accept_rate_crc']:.3f} | "
                f"Naive joint={res['test_joint_risk_naive']:.4f}"
            )
