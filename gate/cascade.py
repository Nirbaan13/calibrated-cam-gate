"""Multi-stage cascade runtime assurance pipeline (Section 4.2 & 3.8).

Stages:
  A: Proposer -> G0 -> G1 -> G2(lam_A)
  B: Deterministic-cap Refiner -> G0 -> G1 -> G2(lam_B) (wall-clock deadline as backstop)
  F: Pre-validated Fallback -> G0 -> G1 -> G2(lam_F)
  Escalate: Largest-allowed risk-reducing burn + ground flag
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable
import numpy as np

from gate.g0 import sanity_g0
from gate.g1 import indep_g1
from proposers.analytic import propose_analytic_tangential
from sim.propagators import rtn_matrix
from sim.scenarios import ConjunctionScenario


@dataclass(frozen=True)
class CascadeDecision:
    dv: np.ndarray
    branch: str                  # "accepted_A", "accepted_B", "fallback", "escalate"
    log10_pc_hat: float
    total_latency_s: float
    stage_latencies_s: dict[str, float]
    deadline_missed: bool


def max_risk_reduction(scenario: ConjunctionScenario, mode: str = "j2_cw") -> np.ndarray:
    """Apply largest-allowed tangential burn (+T or -T) that minimizes runtime Pc."""
    from evaluators.runtime_pc import evaluate_runtime_pc

    Q0 = rtn_matrix(scenario.state_p_t0)
    t_hat = Q0[1]
    dv_plus = scenario.dv_max * t_hat
    dv_minus = -scenario.dv_max * t_hat
    p_plus = evaluate_runtime_pc(scenario, dv_plus, mode=mode).log10_pc_hat
    p_minus = evaluate_runtime_pc(scenario, dv_minus, mode=mode).log10_pc_hat
    return dv_plus if p_plus <= p_minus else dv_minus


def decide(
    scenario: ConjunctionScenario,
    proposer: Callable[[ConjunctionScenario], np.ndarray],
    refiner: Callable[[ConjunctionScenario, np.ndarray, int], np.ndarray],
    lam_A: float,
    lam_B: float,
    lam_F: float,
    iter_cap: int = 10,
    deadline_s: float = 0.05,
    runtime_mode: str = "j2_cw",
    fallback_fn: Callable[[ConjunctionScenario], np.ndarray] | None = None,
) -> CascadeDecision:
    """Execute the full runtime assurance cascade and record per-stage wall-clock timings."""
    t_start = time.perf_counter()
    log_plim = float(np.log10(scenario.p_lim))
    timings: dict[str, float] = {}

    # Stage A: Proposer + G0 + G1 + G2(lam_A)
    t0 = time.perf_counter()
    c = proposer(scenario)
    timings["proposer"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    g0_a = sanity_g0(scenario, c)
    g1_a = indep_g1(scenario, c, mode=runtime_mode) if g0_a else None
    timings["gate_A"] = time.perf_counter() - t0

    if g0_a and g1_a is not None and g1_a.passed and (g1_a.runtime.log10_pc_hat + lam_A <= log_plim):
        total = time.perf_counter() - t_start
        return CascadeDecision(
            dv=c,
            branch="accepted_A",
            log10_pc_hat=g1_a.runtime.log10_pc_hat,
            total_latency_s=total,
            stage_latencies_s=timings,
            deadline_missed=(total > deadline_s),
        )

    # Stage B: Deterministic-cap Refiner (wall-clock only as backstop)
    t0 = time.perf_counter()
    c2 = refiner(scenario, c, iter_cap)
    timings["refiner"] = time.perf_counter() - t0

    if (time.perf_counter() - t_start) < deadline_s:
        t0 = time.perf_counter()
        g0_b = sanity_g0(scenario, c2)
        g1_b = indep_g1(scenario, c2, mode=runtime_mode) if g0_b else None
        timings["gate_B"] = time.perf_counter() - t0

        if g0_b and g1_b is not None and g1_b.passed and (g1_b.runtime.log10_pc_hat + lam_B <= log_plim):
            total = time.perf_counter() - t_start
            return CascadeDecision(
                dv=c2,
                branch="accepted_B",
                log10_pc_hat=g1_b.runtime.log10_pc_hat,
                total_latency_s=total,
                stage_latencies_s=timings,
                deadline_missed=(total > deadline_s),
            )

    # Stage F: Pre-validated Fallback
    t0 = time.perf_counter()
    if fallback_fn is None:
        f = propose_analytic_tangential(scenario, target_log10_pc=log_plim - max(0.5, lam_F), mode=runtime_mode)
    else:
        f = fallback_fn(scenario)
    timings["fallback"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    g0_f = sanity_g0(scenario, f)
    g1_f = indep_g1(scenario, f, mode=runtime_mode) if g0_f else None
    timings["gate_F"] = time.perf_counter() - t0

    if g0_f and g1_f is not None and g1_f.passed and (g1_f.runtime.log10_pc_hat + lam_F <= log_plim):
        total = time.perf_counter() - t_start
        return CascadeDecision(
            dv=f,
            branch="fallback",
            log10_pc_hat=g1_f.runtime.log10_pc_hat,
            total_latency_s=total,
            stage_latencies_s=timings,
            deadline_missed=(total > deadline_s),
        )

    # Escalate: maximum risk-reducing burn + ground flag
    t0 = time.perf_counter()
    e_dv = max_risk_reduction(scenario, mode=runtime_mode)
    e_g1 = indep_g1(scenario, e_dv, mode=runtime_mode)
    timings["escalate"] = time.perf_counter() - t0
    total = time.perf_counter() - t_start
    return CascadeDecision(
        dv=e_dv,
        branch="escalate",
        log10_pc_hat=e_g1.runtime.log10_pc_hat,
        total_latency_s=total,
        stage_latencies_s=timings,
        deadline_missed=(total > deadline_s),
    )
