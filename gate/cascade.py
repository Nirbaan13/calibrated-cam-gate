"""Unified multi-stage cascade runtime assurance pipeline (single source of truth).

Used identically by calibration, offline evaluation, and online latency benchmarking:
  - Stage A: Proposer -> G0 -> G1 -> G2(lam_A)
  - Stage B: Deterministic-cap Refiner -> G0 -> G1 -> G2(lam_B) (optional wall-clock backstop)
  - Stage F: Pre-validated lambda-independent Fallback -> G0 -> G1 -> G2(lam_F)
  - Escalate: Largest-allowed risk-reducing burn (`max_risk_reduction`) + ground flag

Every stage candidate (A, B, F, E) is strictly independent of (lam_A, lam_B, lam_F),
preserving monotonicity for Conformal Risk Control. Failed G0/G1 checks return
phat = +inf (never 0.0). Total executed risk counts EVERY executed burn including escalations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import time
from typing import Callable
import numpy as np

from gate.g0 import sanity_g0
from gate.g1 import indep_g1
from proposers.analytic import propose_analytic_tangential
from proposers.polynomial import refine_candidate
from sim.propagators import rtn_matrix
from sim.scenarios import ConjunctionScenario


@dataclass(frozen=True)
class CascadeConfig:
    """Shared configuration across calibration, testing, and hardware latency runs."""

    runtime_mode: str = "j2_stm"
    iter_cap: int = 6
    cov_inflate: float = 1.5
    dv_shrink: float = 0.85
    refiner_target_log10_pc: float = -18.0
    fallback_target_log10_pc: float = -22.0
    escalate_target_log10_pc: float = -28.0
    fallback_search_mode: str = "j2_stm"
    deadline_s: float = 0.05


def _inflated_scenario(scenario: ConjunctionScenario, cov_inflate: float) -> ConjunctionScenario:
    """Inflate initial covariances by the declared fault-envelope upper bound (onboard-only)."""
    if cov_inflate == 1.0:
        return scenario
    return replace(
        scenario,
        cov_p_t0=scenario.cov_p_t0 * cov_inflate,
        cov_s_t0=scenario.cov_s_t0 * cov_inflate,
    )


def _scale_and_clip_dv(dv: np.ndarray, dv_shrink: float, dv_max: float) -> np.ndarray:
    dv_scaled = dv / max(dv_shrink, 1e-6)
    norm = float(np.linalg.norm(dv_scaled))
    if norm > dv_max:
        return dv_scaled * (dv_max / norm)
    return dv_scaled


@dataclass(frozen=True)
class CascadeDecision:
    dv: np.ndarray
    branch: str                  # "accepted_A", "accepted_B", "fallback", "escalate"
    log10_pc_hat: float
    total_latency_s: float
    stage_latencies_s: dict[str, float]
    deadline_missed: bool


@dataclass(frozen=True)
class CascadeCandidates:
    """All four lambda-independent stage candidates and their G0/G1 runtime scores."""

    dv_A: np.ndarray
    phat_A: float
    dv_B: np.ndarray
    phat_B: float
    dv_F: np.ndarray
    phat_F: float
    dv_E: np.ndarray
    phat_E: float


def check_stage(
    scenario: ConjunctionScenario,
    dv: np.ndarray,
    mode: str = "j2_stm",
    cov_inflate: float = 1.5,
) -> tuple[bool, float]:
    """Run G0 + independent G1 (under declared cov_inflate); return (passed, phat) with phat=+inf on failure."""
    if not sanity_g0(scenario, dv):
        return False, float(np.inf)
    sc_eval = _inflated_scenario(scenario, cov_inflate)
    g1 = indep_g1(sc_eval, dv, mode=mode)
    if not g1.passed or not np.isfinite(g1.runtime.log10_pc_hat):
        return False, float(np.inf)
    return True, float(g1.runtime.log10_pc_hat)


def default_refiner(
    scenario: ConjunctionScenario,
    dv_init: np.ndarray,
    iter_cap: int,
    config: CascadeConfig | None = None,
) -> np.ndarray:
    """Deterministic-cap Stage B fault-aware 3D minimum-norm refiner."""
    cfg = config or CascadeConfig()
    sc_inf = _inflated_scenario(scenario, cfg.cov_inflate)
    dv_eff = refine_candidate(
        sc_inf, dv_init=dv_init, iter_cap=iter_cap, target_log10_pc=cfg.refiner_target_log10_pc
    )
    return _scale_and_clip_dv(dv_eff, cfg.dv_shrink, scenario.dv_max)


def default_fallback(scenario: ConjunctionScenario, config: CascadeConfig | None = None) -> np.ndarray:
    """Pre-validated, lambda-independent Stage F fault-aware tangential fallback maneuver."""
    cfg = config or CascadeConfig()
    sc_inf = _inflated_scenario(scenario, cfg.cov_inflate)
    dv_eff = propose_analytic_tangential(
        sc_inf, target_log10_pc=cfg.fallback_target_log10_pc, mode=cfg.fallback_search_mode
    )
    return _scale_and_clip_dv(dv_eff, cfg.dv_shrink, scenario.dv_max)


def max_risk_reduction(
    scenario: ConjunctionScenario,
    mode: str = "j2_stm",
    config: CascadeConfig | None = None,
) -> np.ndarray:
    """Fault-aware safe escalation burn targeting escalate_target_log10_pc (capped at dv_max)."""
    cfg = config or CascadeConfig(runtime_mode=mode)
    sc_inf = _inflated_scenario(scenario, cfg.cov_inflate)
    dv_eff = propose_analytic_tangential(
        sc_inf, target_log10_pc=cfg.escalate_target_log10_pc, mode=cfg.fallback_search_mode
    )
    return _scale_and_clip_dv(dv_eff, cfg.dv_shrink, scenario.dv_max)


def evaluate_cascade_candidates(
    scenario: ConjunctionScenario,
    proposer: Callable[[ConjunctionScenario], np.ndarray],
    refiner: Callable[[ConjunctionScenario, np.ndarray, int], np.ndarray] | None = None,
    fallback_fn: Callable[[ConjunctionScenario], np.ndarray] | None = None,
    config: CascadeConfig | None = None,
) -> CascadeCandidates:
    """Compute all 4 lambda-independent stage candidates using the exact same functions as decide()."""
    cfg = config or CascadeConfig()
    ref_fn = refiner or (lambda s, c, cap: default_refiner(s, c, cap, cfg))
    fb_fn = fallback_fn or (lambda s: default_fallback(s, cfg))

    dv_a = proposer(scenario)
    _, phat_a = check_stage(scenario, dv_a, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)

    dv_b = ref_fn(scenario, dv_a, cfg.iter_cap)
    _, phat_b = check_stage(scenario, dv_b, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)

    dv_f = fb_fn(scenario)
    _, phat_f = check_stage(scenario, dv_f, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)

    dv_e = max_risk_reduction(scenario, mode=cfg.runtime_mode, config=cfg)
    _, phat_e = check_stage(scenario, dv_e, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)

    return CascadeCandidates(
        dv_A=dv_a, phat_A=phat_a,
        dv_B=dv_b, phat_B=phat_b,
        dv_F=dv_f, phat_F=phat_f,
        dv_E=dv_e, phat_E=phat_e,
    )


def route_cascade_decision(
    cands: CascadeCandidates,
    lam_A: float,
    lam_B: float,
    lam_F: float,
    log_plim: float = -4.0,
) -> tuple[np.ndarray, str, float]:
    """Deterministic routing identical to decide(..., enforce_deadline=False)."""
    if np.isfinite(cands.phat_A) and (cands.phat_A + lam_A <= log_plim):
        return cands.dv_A, "accepted_A", cands.phat_A
    if np.isfinite(cands.phat_B) and (cands.phat_B + lam_B <= log_plim):
        return cands.dv_B, "accepted_B", cands.phat_B
    if np.isfinite(cands.phat_F) and (cands.phat_F + lam_F <= log_plim):
        return cands.dv_F, "fallback", cands.phat_F
    return cands.dv_E, "escalate", cands.phat_E


def decide(
    scenario: ConjunctionScenario,
    proposer: Callable[[ConjunctionScenario], np.ndarray],
    refiner: Callable[[ConjunctionScenario, np.ndarray, int], np.ndarray] | None = None,
    lam_A: float = 0.0,
    lam_B: float = 0.0,
    lam_F: float = 0.0,
    iter_cap: int = 6,
    deadline_s: float = 0.05,
    runtime_mode: str = "j2_stm",
    fallback_fn: Callable[[ConjunctionScenario], np.ndarray] | None = None,
    config: CascadeConfig | None = None,
    enforce_deadline: bool = True,
) -> CascadeDecision:
    """Execute the full runtime assurance cascade and record per-stage wall-clock timings."""
    cfg = config or CascadeConfig(runtime_mode=runtime_mode, iter_cap=iter_cap, deadline_s=deadline_s)
    ref_fn = refiner or (lambda s, c, cap: default_refiner(s, c, cap, cfg))
    fb_fn = fallback_fn or (lambda s: default_fallback(s, cfg))

    t_start = time.perf_counter()
    log_plim = float(np.log10(scenario.p_lim))
    timings: dict[str, float] = {}

    # Stage A: Proposer + G0 + G1 + G2(lam_A)
    t0 = time.perf_counter()
    c = proposer(scenario)
    timings["proposer"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ok_a, phat_a = check_stage(scenario, c, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
    timings["gate_A"] = time.perf_counter() - t0

    if ok_a and (phat_a + lam_A <= log_plim):
        total = time.perf_counter() - t_start
        return CascadeDecision(
            dv=c,
            branch="accepted_A",
            log10_pc_hat=phat_a,
            total_latency_s=total,
            stage_latencies_s=timings,
            deadline_missed=(total > cfg.deadline_s),
        )

    # Stage B: Deterministic-cap Refiner (wall-clock backstop only when enforce_deadline=True)
    t0 = time.perf_counter()
    c2 = ref_fn(scenario, c, cfg.iter_cap)
    timings["refiner"] = time.perf_counter() - t0

    within_deadline = (not enforce_deadline) or ((time.perf_counter() - t_start) < cfg.deadline_s)
    if within_deadline:
        t0 = time.perf_counter()
        ok_b, phat_b = check_stage(scenario, c2, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
        timings["gate_B"] = time.perf_counter() - t0

        if ok_b and (phat_b + lam_B <= log_plim):
            total = time.perf_counter() - t_start
            return CascadeDecision(
                dv=c2,
                branch="accepted_B",
                log10_pc_hat=phat_b,
                total_latency_s=total,
                stage_latencies_s=timings,
                deadline_missed=(total > cfg.deadline_s),
            )

    # Stage F: Pre-validated lambda-independent Fallback
    t0 = time.perf_counter()
    f = fb_fn(scenario)
    timings["fallback"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ok_f, phat_f = check_stage(scenario, f, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
    timings["gate_F"] = time.perf_counter() - t0

    if ok_f and (phat_f + lam_F <= log_plim):
        total = time.perf_counter() - t_start
        return CascadeDecision(
            dv=f,
            branch="fallback",
            log10_pc_hat=phat_f,
            total_latency_s=total,
            stage_latencies_s=timings,
            deadline_missed=(total > cfg.deadline_s),
        )

    # Escalate: fault-aware safe escalation burn + ground flag
    t0 = time.perf_counter()
    e_dv = max_risk_reduction(scenario, mode=cfg.runtime_mode, config=cfg)
    _, phat_e = check_stage(scenario, e_dv, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
    timings["escalate"] = time.perf_counter() - t0
    total = time.perf_counter() - t_start
    return CascadeDecision(
        dv=e_dv,
        branch="escalate",
        log10_pc_hat=phat_e,
        total_latency_s=total,
        stage_latencies_s=timings,
        deadline_missed=(total > cfg.deadline_s),
    )


def compute_cascade_metrics(
    phat_A: np.ndarray,
    phat_B: np.ndarray,
    phat_F: np.ndarray,
    u_A: np.ndarray,
    u_B: np.ndarray,
    u_F: np.ndarray,
    u_E: np.ndarray,
    dv_A: np.ndarray,
    dv_B: np.ndarray,
    dv_F: np.ndarray,
    dv_E: np.ndarray,
    lam_A: float,
    lam_B: float,
    lam_F: float,
    log_plim: float = -4.0,
) -> dict[str, float]:
    """Evaluate both gated risk (A/B/F) AND total executed risk (including escalations E)."""
    acc_A = np.isfinite(phat_A) & ((phat_A + lam_A) <= log_plim)
    acc_B = (~acc_A) & np.isfinite(phat_B) & ((phat_B + lam_B) <= log_plim)
    acc_F = (~acc_A) & (~acc_B) & np.isfinite(phat_F) & ((phat_F + lam_F) <= log_plim)
    esc = (~acc_A) & (~acc_B) & (~acc_F)

    n = len(phat_A)
    gated_deliv = acc_A | acc_B | acc_F
    unsafe_gated = (acc_A & (u_A == 1)) | (acc_B & (u_B == 1)) | (acc_F & (u_F == 1))
    unsafe_esc = esc & (u_E == 1)
    unsafe_total = unsafe_gated | unsafe_esc

    dv_executed = np.where(acc_A, dv_A, np.where(acc_B, dv_B, np.where(acc_F, dv_F, dv_E)))

    m_gated = int(gated_deliv.sum())
    n_esc = int(esc.sum())
    return {
        "n": float(n),
        "gated_joint_risk": float(unsafe_gated.sum()) / n if n > 0 else 0.0,
        "gated_cond_risk": float(unsafe_gated.sum()) / m_gated if m_gated > 0 else 0.0,
        "total_executed_risk": float(unsafe_total.sum()) / n if n > 0 else 0.0,
        "escalate_rate": n_esc / n if n > 0 else 0.0,
        "escalate_unsafe_rate": float(unsafe_esc.sum()) / n_esc if n_esc > 0 else 0.0,
        "accept_A_rate": float(acc_A.mean()),
        "accept_B_rate": float(acc_B.mean()),
        "fallback_rate": float(acc_F.mean()),
        "gated_delivery_rate": m_gated / n if n > 0 else 0.0,
        "mean_dv_executed": float(np.mean(dv_executed)),
    }


def save_calibrated_lambdas(path: Path | str, payload: dict) -> Path:
    """Persist calibrated (lam_A, lam_B, lam_F) and provenance metadata to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return p


def load_calibrated_lambdas(path: Path | str) -> dict:
    """Load calibrated lambdas from JSON; raises FileNotFoundError if missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Calibrated lambdas file not found: {p}. Run calibration before latency benchmarking."
        )
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)
