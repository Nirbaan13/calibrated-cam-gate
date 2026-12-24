"""Multi-stage cascade calibration and evaluation using the single unified `gate.cascade` pipeline.

Uses fresh Kelvins-anchored R0 scenarios from a disjoint seed block
(`SEED_BLOCKS["dataset_R0"][0] + 10_000`, disjoint from P1 training `0..2999`,
Phase 3, Phase 7, and ARM64) so Table 4 risk and latency share the exact same
Kelvins encounter distribution and `CascadeConfig`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from evaluators.reference_pc import evaluate_reference_pc
from gate.calibrate_crc import crc_lambda, default_lambda_grid
from gate.cascade import (
    CascadeConfig,
    check_stage,
    compute_cascade_metrics,
    default_fallback,
    default_refiner,
    max_risk_reduction,
    save_calibrated_lambdas,
)
from proposers.analytic import propose_analytic_tangential
from proposers.base import extract_scenario_features
from proposers.nn import SupervisedMLPProposer
from proposers.polynomial import solve_cam_recursive_poly
from proposers.rl import PPOProposer
from sim.faults import FaultEnvelope, locked_fault_envelope, narrow_sensitivity_envelope, sample_fault
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS

_W_P1 = None
_W_P2 = None


def _get_models(model_dir: str):
    global _W_P1, _W_P2
    if _W_P1 is None:
        _W_P1 = SupervisedMLPProposer.load(Path(model_dir) / "p1_mlp.pt")
    if _W_P2 is None:
        _W_P2 = PPOProposer.load(Path(model_dir) / "p2_ppo.pt")
    return _W_P1, _W_P2


def _scenario_worker(args):
    i, seed, split, envelope, cfg, model_dir = args
    p1, p2 = _get_models(model_dir)
    sc = generate_leo_conjunction(
        f"p5_{split}_{i:05d}", rng=np.random.default_rng(seed), regime_id="R0", split=split, force_seed=seed
    )
    feats = extract_scenario_features(sc)
    fault = sample_fault(envelope, np.random.default_rng(seed + 50_000))

    # Stage F & Stage E (proposer-independent)
    dv_f = default_fallback(sc, cfg)
    _, phat_f = check_stage(sc, dv_f, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
    ref_f = evaluate_reference_pc(sc, dv_f, fault=fault)

    dv_e = max_risk_reduction(sc, mode=cfg.runtime_mode, config=cfg)
    _, phat_e = check_stage(sc, dv_e, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
    ref_e = evaluate_reference_pc(sc, dv_e, fault=fault)

    # Fair fault-aware target for P3_poly and P4_analytic matching P1_mlp training objective
    sc_inf = replace(sc, cov_p_t0=sc.cov_p_t0 * cfg.cov_inflate, cov_s_t0=sc.cov_s_t0 * cfg.cov_inflate)

    def _clip(dv):
        dv_s = dv / max(cfg.dv_shrink, 1e-6)
        n = float(np.linalg.norm(dv_s))
        return dv_s * (sc.dv_max / n) if n > sc.dv_max else dv_s

    dvs_a = {
        "P1_mlp": p1.propose(sc, feats=feats),
        "P2_ppo": p2.propose(sc, feats=feats),
        "P3_poly": _clip(solve_cam_recursive_poly(sc_inf, dv_init=None, target_log10_pc=-16.0, iter_cap=6).dv),
        "P4_analytic": _clip(propose_analytic_tangential(sc_inf, target_log10_pc=-16.0, mode=cfg.fallback_search_mode)),
    }

    out = {
        "split": split,
        "phat_F": phat_f, "u_F": ref_f.unsafe, "dv_F": float(np.linalg.norm(dv_f)),
        "phat_E": phat_e, "u_E": ref_e.unsafe, "dv_E": float(np.linalg.norm(dv_e)),
    }
    for pname, dv_a in dvs_a.items():
        _, phat_a = check_stage(sc, dv_a, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
        ref_a = evaluate_reference_pc(sc, dv_a, fault=fault)
        dv_b = default_refiner(sc, dv_a, cfg.iter_cap, cfg)
        _, phat_b = check_stage(sc, dv_b, mode=cfg.runtime_mode, cov_inflate=cfg.cov_inflate)
        ref_b = evaluate_reference_pc(sc, dv_b, fault=fault)
        out[f"{pname}_phat_A"] = phat_a
        out[f"{pname}_u_A"] = ref_a.unsafe
        out[f"{pname}_dv_A"] = float(np.linalg.norm(dv_a))
        out[f"{pname}_phat_B"] = phat_b
        out[f"{pname}_u_B"] = ref_b.unsafe
        out[f"{pname}_dv_B"] = float(np.linalg.norm(dv_b))
    return out


def run_phase5(
    n_cal: int = 1500,
    n_test: int = 1500,
    model_dir: Path = Path("results/models"),
    proposers: tuple[str, ...] = ("P1_mlp", "P2_ppo", "P3_poly", "P4_analytic"),
    envelope: FaultEnvelope | None = None,
    alpha_single: float = 0.01,
    alpha_cascade: float = 0.02,
    cfg: CascadeConfig | None = None,
    workers: int | None = None,
) -> pd.DataFrame:
    if envelope is None:
        envelope = locked_fault_envelope()
    if cfg is None:
        cfg = CascadeConfig()

    seed_base = SEED_BLOCKS["dataset_R0"][0] + 10_000
    n_tot = n_cal + n_test
    tasks = [
        (i, seed_base + i, "cal" if i < n_cal else "test", envelope, cfg, str(model_dir))
        for i in range(n_tot)
    ]

    t0 = time.perf_counter()
    n_workers = workers or max(1, min(os.cpu_count() or 1, 8))
    print(f"=== Phase 5 Unified Cascade ({envelope.name}, n_cal={n_cal}, n_test={n_test}, {n_workers} workers) ===", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_scenario_worker, tasks, chunksize=16))
    df = pd.DataFrame(rows)
    print(f"Evaluated {n_tot} Kelvins scenarios across 4 proposers in {time.perf_counter()-t0:.1f}s", flush=True)

    cal = df[df["split"] == "cal"]
    te = df[df["split"] == "test"]
    lams = default_lambda_grid(26.0, 2601)

    alpha_A = 0.45 * alpha_cascade
    alpha_B = 0.35 * alpha_cascade
    alpha_F = 0.20 * alpha_cascade

    calibrated_lambdas: dict[str, dict] = {
        "envelope": envelope.name,
        "alpha_single": alpha_single,
        "alpha_cascade": alpha_cascade,
        "n_cal": n_cal,
        "n_test": n_test,
        "config": {
            "runtime_mode": cfg.runtime_mode,
            "iter_cap": cfg.iter_cap,
            "cov_inflate": cfg.cov_inflate,
            "dv_shrink": cfg.dv_shrink,
            "refiner_target_log10_pc": cfg.refiner_target_log10_pc,
            "fallback_target_log10_pc": cfg.fallback_target_log10_pc,
            "escalate_target_log10_pc": cfg.escalate_target_log10_pc,
            "fallback_search_mode": cfg.fallback_search_mode,
        },
        "proposers": {},
    }

    summary_rows = []
    lam_F = crc_lambda(cal["phat_F"].to_numpy(), cal["u_F"].to_numpy(), alpha=alpha_F, lams=lams)

    for pname in proposers:
        lam_s = crc_lambda(cal[f"{pname}_phat_A"].to_numpy(), cal[f"{pname}_u_A"].to_numpy(), alpha=alpha_single, lams=lams)
        lam_A = crc_lambda(cal[f"{pname}_phat_A"].to_numpy(), cal[f"{pname}_u_A"].to_numpy(), alpha=alpha_A, lams=lams)
        lam_B = crc_lambda(cal[f"{pname}_phat_B"].to_numpy(), cal[f"{pname}_u_B"].to_numpy(), alpha=alpha_B, lams=lams)

        calibrated_lambdas["proposers"][pname] = {
            "lam_A": None if np.isinf(lam_A) else float(lam_A),
            "lam_B": None if np.isinf(lam_B) else float(lam_B),
            "lam_F": None if np.isinf(lam_F) else float(lam_F),
            "lam_single_crc": None if np.isinf(lam_s) else float(lam_s),
        }

        mc = compute_cascade_metrics(
            phat_A=te[f"{pname}_phat_A"].to_numpy(),
            phat_B=te[f"{pname}_phat_B"].to_numpy(),
            phat_F=te["phat_F"].to_numpy(),
            u_A=te[f"{pname}_u_A"].to_numpy(),
            u_B=te[f"{pname}_u_B"].to_numpy(),
            u_F=te["u_F"].to_numpy(),
            u_E=te["u_E"].to_numpy(),
            dv_A=te[f"{pname}_dv_A"].to_numpy(),
            dv_B=te[f"{pname}_dv_B"].to_numpy(),
            dv_F=te["dv_F"].to_numpy(),
            dv_E=te["dv_E"].to_numpy(),
            lam_A=lam_A, lam_B=lam_B, lam_F=lam_F,
        )
        summary_rows.append({
            "envelope": envelope.name,
            "proposer": pname,
            "gate": f"Cascade-CRC (a={alpha_cascade})",
            "lam_A": lam_A,
            "lam_B": lam_B,
            "lam_F": lam_F,
            "accept_A_rate": mc["accept_A_rate"],
            "accept_B_rate": mc["accept_B_rate"],
            "fallback_rate": mc["fallback_rate"],
            "escalate_rate": mc["escalate_rate"],
            "gated_joint_risk": mc["gated_joint_risk"],
            "total_executed_risk": mc["total_executed_risk"],
            "mean_dv_executed": mc["mean_dv_executed"],
        })

    out_df = pd.DataFrame(summary_rows)
    out_pq = Path("results") / f"cascade_summary_R0_{envelope.name}.parquet"
    out_df.to_parquet(out_pq, index=False)

    lam_path = Path("results") / f"calibrated_lambdas_{envelope.name}.json"
    save_calibrated_lambdas(lam_path, calibrated_lambdas)

    print(f"\nSaved {out_pq} and {lam_path}:", flush=True)
    print(out_df.to_string(index=False), flush=True)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", choices=["locked_spec", "narrow_sensitivity"], default="locked_spec")
    parser.add_argument("--missed-burn-prob", type=float, default=0.001)
    parser.add_argument("--n-cal", type=int, default=1500)
    parser.add_argument("--n-test", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    env = (
        locked_fault_envelope()
        if args.envelope == "locked_spec"
        else narrow_sensitivity_envelope(missed_burn_prob=args.missed_burn_prob)
    )
    run_phase5(n_cal=args.n_cal, n_test=args.n_test, envelope=env, workers=args.workers)


if __name__ == "__main__":
    main()
