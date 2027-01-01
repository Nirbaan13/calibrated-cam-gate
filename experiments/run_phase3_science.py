"""Phase 3 Stronger Science Pilot & 20-Seed Experiment Runner.

Runs:
  Part A: Stronger baselines & delta-v at matched risk (20 calibration seeds)
    - Fixed-target P3 optimizer (targets 1e-5, 1e-6, 1e-7, 1e-8)
    - Chance-constrained / robust CAM (propose_robust_cam)
    - Single-stage CRC (P1_mlp -> G2 -> escalate)
    - Full 3-stage Cascade CRC (A -> B -> F -> escalate)
    Evaluated under locked_fault_envelope() (and optionally narrow_sensitivity).

  Part B: Onboard-observable shift indicators replacing oracle regime labels (R0-R6, 20 seeds)
    - Shift detection rate & AUROC from 1-orbit J2-vs-GNSS OD residuals
    - Unadjusted R0-CRC vs CDM-only Weighted CRC vs Onboard-Observable Weighted CRC
      vs Onboard Shift-Adaptive Gate vs Oracle Mondrian CRC (reference).

Outputs:
  results/phase3_baselines_20seed_<env>.parquet
  results/phase3_shift_onboard_20seed_<env>.parquet
  results/phase3_summary_<env>.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from evaluators.reference_pc import evaluate_reference_pc
from experiments.run_phase6_shift_and_faults import _estimate_density_ratios
from gate.calibrate_crc import crc_lambda, default_lambda_grid, evaluate_gate, weighted_crc_lambda
from gate.cascade import (
    CascadeConfig,
    check_stage,
    compute_cascade_metrics,
    evaluate_cascade_candidates,
)
from gate.shift_monitor import OnboardShiftDetector, extract_onboard_shift_features
from proposers.base import extract_scenario_features
from proposers.nn import SupervisedMLPProposer
from proposers.robust_cam import propose_fixed_target_cam, propose_robust_cam
from sim.faults import FaultEnvelope, locked_fault_envelope, narrow_sensitivity_envelope, sample_fault
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS

_WORKER_P1 = None


def _get_p1(model_path: str) -> SupervisedMLPProposer:
    global _WORKER_P1
    if _WORKER_P1 is None:
        _WORKER_P1 = SupervisedMLPProposer.load(Path(model_path))
    return _WORKER_P1


def _baseline_worker(args):
    i, seed, envelope, model_path = args
    p1 = _get_p1(model_path)
    rng = np.random.default_rng(seed)
    sc = generate_leo_conjunction(f"p3_base_{i:05d}", rng=rng, regime_id="R0", split="test", force_seed=seed)
    feats = extract_scenario_features(sc)
    cfg = CascadeConfig(runtime_mode="j2_stm")

    # Shared fault draw per scenario for paired comparison across all methods
    fault = sample_fault(envelope, np.random.default_rng(seed + 50_000))

    # Full 3-stage cascade candidates (A, B, F, E)
    cands = evaluate_cascade_candidates(sc, lambda s: p1.propose(s, feats=feats), config=cfg)
    ref_A = evaluate_reference_pc(sc, cands.dv_A, fault=fault)
    ref_B = evaluate_reference_pc(sc, cands.dv_B, fault=fault)
    ref_F = evaluate_reference_pc(sc, cands.dv_F, fault=fault)
    ref_E = evaluate_reference_pc(sc, cands.dv_E, fault=fault)

    row = {
        "seed": seed,
        "phat_A": cands.phat_A, "u_A": ref_A.unsafe, "dv_A": float(np.linalg.norm(cands.dv_A)),
        "phat_B": cands.phat_B, "u_B": ref_B.unsafe, "dv_B": float(np.linalg.norm(cands.dv_B)),
        "phat_F": cands.phat_F, "u_F": ref_F.unsafe, "dv_F": float(np.linalg.norm(cands.dv_F)),
        "phat_E": cands.phat_E, "u_E": ref_E.unsafe, "dv_E": float(np.linalg.norm(cands.dv_E)),
    }

    # Fixed-target P3 optimizer baselines: 1e-5, 1e-6, 1e-7, 1e-8
    for tgt in (-5, -6, -7, -8):
        dv_t = propose_fixed_target_cam(sc, target_log10_pc=float(tgt), iter_cap=8)
        ref_t = evaluate_reference_pc(sc, dv_t, fault=fault)
        row[f"u_fix_{abs(tgt)}"] = ref_t.unsafe
        row[f"dv_fix_{abs(tgt)}"] = float(np.linalg.norm(dv_t))

    # Chance-constrained / robust CAM baselines (alpha=0.01 and alpha=0.05)
    for tag, a_rob in (("001", 0.01), ("005", 0.05)):
        dv_r = propose_robust_cam(sc, envelope, alpha=a_rob, mode="j2_stm", seed=seed + 70_000)
        ref_r = evaluate_reference_pc(sc, dv_r, fault=fault)
        row[f"u_rob_{tag}"] = ref_r.unsafe
        row[f"dv_rob_{tag}"] = float(np.linalg.norm(dv_r))

    # Fixed along-track (+T) heuristic baselines (no AI, no gate, no backup)
    from sim.propagators import rtn_matrix
    t_hat = rtn_matrix(sc.state_p_t0)[1]
    for dm_tag, dm_val in (("010", 0.10), ("020", 0.20), ("036", 0.36), ("060", 0.60), ("100", 1.00)):
        ref_ft = evaluate_reference_pc(sc, dm_val * t_hat, fault=fault)
        row[f"u_ft_{dm_tag}"] = ref_ft.unsafe
        row[f"dv_ft_{dm_tag}"] = dm_val

    return row


def _shift_worker(args):
    i, regime_id, seed, envelope, model_path = args
    p1 = _get_p1(model_path)
    rng = np.random.default_rng(seed)
    sc = generate_leo_conjunction(f"p3_sh_{regime_id}_{i:05d}", rng=rng, regime_id=regime_id, split="test", force_seed=seed)
    feats = extract_scenario_features(sc)
    z_onboard = extract_onboard_shift_features(sc, obs_horizon_s=5400.0, gnss_sigma_m=5.0, seed=seed + 30_000)

    cfg = CascadeConfig(runtime_mode="j2_stm")
    cands = evaluate_cascade_candidates(sc, lambda s: p1.propose(s, feats=feats), config=cfg)
    fault = sample_fault(envelope, np.random.default_rng(seed + 50_000))
    ref_A = evaluate_reference_pc(sc, cands.dv_A, fault=fault)
    ref_E = evaluate_reference_pc(sc, cands.dv_E, fault=fault)

    return {
        "regime": regime_id,
        "phat_A": cands.phat_A,
        "u_A": ref_A.unsafe,
        "dv_A": float(np.linalg.norm(cands.dv_A)),
        "u_E": ref_E.unsafe,
        "dv_E": float(np.linalg.norm(cands.dv_E)),
        "x_cdm": feats.x,
        "z_onboard": z_onboard,
    }


def _auroc(scores_neg: np.ndarray, scores_pos: np.ndarray) -> float:
    """Mann-Whitney U AUROC (no sklearn dependency)."""
    y = np.concatenate([np.zeros(len(scores_neg)), np.ones(len(scores_pos))])
    s = np.concatenate([scores_neg, scores_pos])
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    n1 = float(len(scores_pos))
    n0 = float(len(scores_neg))
    u = ranks[len(scores_neg):].sum() - n1 * (n1 + 1.0) / 2.0
    return float(u / max(n0 * n1, 1.0))


def _summarize_20seeds(vals: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "p05": float(np.percentile(vals, 5)),
        "p95": float(np.percentile(vals, 95)),
    }


def run_phase3(
    n_base_pool: int = 800,
    n_shift_per_regime: int = 300,
    n_cal_seeds: int = 20,
    envelope_mode: str = "locked_spec",
    missed_burn_prob: float = 0.001,
    model_path: Path = Path("results/models/p1_mlp.pt"),
    workers: int | None = None,
    out_dir: Path = Path("results"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers or max(1, min(os.cpu_count() or 1, 8))
    envelope = (
        locked_fault_envelope()
        if envelope_mode == "locked_spec"
        else narrow_sensitivity_envelope(missed_burn_prob=missed_burn_prob)
    )

    seed_base = SEED_BLOCKS["phase3_science"][0]
    t_all = time.perf_counter()

    # ---------------- PART A: Baselines & delta-v at matched risk ----------------
    print(
        f"=== Phase 3 Part A: Baselines & Cascade ({envelope.name}, pool={n_base_pool}, "
        f"{n_cal_seeds} cal seeds, {n_workers} workers) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    tasks_a = [(i, seed_base + i, envelope, str(model_path)) for i in range(n_base_pool)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows_a = list(ex.map(_baseline_worker, tasks_a, chunksize=16))
    df_a = pd.DataFrame(rows_a)
    t_part_a = time.perf_counter() - t0
    print(f"Part A scenario evaluation finished in {t_part_a:.1f}s ({n_base_pool / t_part_a:.1f} scen/s)", flush=True)

    lams = default_lambda_grid(26.0, 2601)
    n_cal = n_base_pool // 2
    base_seed_rows = []

    for s_idx in range(n_cal_seeds):
        perm = np.random.default_rng(910_000 + s_idx).permutation(n_base_pool)
        cal_i, te_i = perm[:n_cal], perm[n_cal:]
        cal = df_a.iloc[cal_i]
        te = df_a.iloc[te_i]

        # Fixed-target baselines (no calibration needed; evaluate on identical test split)
        for tgt in (5, 6, 7, 8):
            base_seed_rows.append({
                "envelope": envelope.name, "cal_seed": s_idx, "alpha": np.nan,
                "method": f"FixedTarget_1e-{tgt}",
                "gated_joint_risk": float(te[f"u_fix_{tgt}"].mean()),
                "total_executed_risk": float(te[f"u_fix_{tgt}"].mean()),
                "accept_A_rate": 1.0,
                "escalate_rate": 0.0,
                "mean_dv_executed": float(te[f"dv_fix_{tgt}"].mean()),
            })

        # Fixed along-track (+T) heuristic baselines (no AI, no gate, no backup)
        for dm_tag, dm_val in (("010", 0.10), ("020", 0.20), ("036", 0.36), ("060", 0.60), ("100", 1.00)):
            base_seed_rows.append({
                "envelope": envelope.name, "cal_seed": s_idx, "alpha": np.nan,
                "method": f"FixedPlusT_{dm_val:.2f}",
                "gated_joint_risk": float(te[f"u_ft_{dm_tag}"].mean()),
                "total_executed_risk": float(te[f"u_ft_{dm_tag}"].mean()),
                "accept_A_rate": 1.0,
                "escalate_rate": 0.0,
                "mean_dv_executed": float(te[f"dv_ft_{dm_tag}"].mean()),
            })

        # Chance-constrained / robust CAM baselines
        for tag, a_rob in (("001", 0.01), ("005", 0.05)):
            base_seed_rows.append({
                "envelope": envelope.name, "cal_seed": s_idx, "alpha": a_rob,
                "method": f"RobustCAM_a{a_rob}",
                "gated_joint_risk": float(te[f"u_rob_{tag}"].mean()),
                "total_executed_risk": float(te[f"u_rob_{tag}"].mean()),
                "accept_A_rate": 1.0,
                "escalate_rate": 0.0,
                "mean_dv_executed": float(te[f"dv_rob_{tag}"].mean()),
            })

        # Uncalibrated fault-aware ablations (no G2 conformal gate)
        for m_lbl, u_col, dv_col in (
            ("FaultAware_P1_NoGate", "u_A", "dv_A"),
            ("FaultAware_Refiner_NoGate", "u_B", "dv_B"),
        ):
            base_seed_rows.append({
                "envelope": envelope.name, "cal_seed": s_idx, "alpha": np.nan,
                "method": m_lbl,
                "gated_joint_risk": float(te[u_col].mean()),
                "total_executed_risk": float(te[u_col].mean()),
                "accept_A_rate": 1.0,
                "escalate_rate": 0.0,
                "mean_dv_executed": float(te[dv_col].mean()),
            })

        # Single-stage CRC vs 3-Stage Cascade CRC at alpha in {0.01, 0.02, 0.05}
        for alpha in (0.01, 0.02, 0.05):
            # Single-stage CRC: P1_mlp -> G2(lam) -> escalate (dv_E, u_E)
            lam_1 = crc_lambda(cal["phat_A"].to_numpy(), cal["u_A"].to_numpy(), alpha=alpha, lams=lams)
            acc_1 = np.isfinite(te["phat_A"].to_numpy()) & ((te["phat_A"].to_numpy() + lam_1) <= -4.0)
            u_gated_1 = acc_1 & (te["u_A"].to_numpy() == 1)
            u_tot_1 = u_gated_1 | ((~acc_1) & (te["u_E"].to_numpy() == 1))
            dv_exec_1 = np.where(acc_1, te["dv_A"].to_numpy(), te["dv_E"].to_numpy())
            base_seed_rows.append({
                "envelope": envelope.name, "cal_seed": s_idx, "alpha": alpha,
                "method": "SingleStage_CRC",
                "gated_joint_risk": float(u_gated_1.mean()),
                "total_executed_risk": float(u_tot_1.mean()),
                "accept_A_rate": float(acc_1.mean()),
                "escalate_rate": float((~acc_1).mean()),
                "mean_dv_executed": float(dv_exec_1.mean()),
            })

            # 3-Stage Cascade CRC (budget split 0.45 / 0.35 / 0.20)
            lam_A = crc_lambda(cal["phat_A"].to_numpy(), cal["u_A"].to_numpy(), alpha=0.45 * alpha, lams=lams)
            lam_B = crc_lambda(cal["phat_B"].to_numpy(), cal["u_B"].to_numpy(), alpha=0.35 * alpha, lams=lams)
            lam_F = crc_lambda(cal["phat_F"].to_numpy(), cal["u_F"].to_numpy(), alpha=0.20 * alpha, lams=lams)
            mc = compute_cascade_metrics(
                phat_A=te["phat_A"].to_numpy(), phat_B=te["phat_B"].to_numpy(), phat_F=te["phat_F"].to_numpy(),
                u_A=te["u_A"].to_numpy(), u_B=te["u_B"].to_numpy(), u_F=te["u_F"].to_numpy(), u_E=te["u_E"].to_numpy(),
                dv_A=te["dv_A"].to_numpy(), dv_B=te["dv_B"].to_numpy(), dv_F=te["dv_F"].to_numpy(), dv_E=te["dv_E"].to_numpy(),
                lam_A=lam_A, lam_B=lam_B, lam_F=lam_F,
            )
            base_seed_rows.append({
                "envelope": envelope.name, "cal_seed": s_idx, "alpha": alpha,
                "method": "Cascade3_CRC",
                "gated_joint_risk": mc["gated_joint_risk"],
                "total_executed_risk": mc["total_executed_risk"],
                "accept_A_rate": mc["accept_A_rate"],
                "escalate_rate": mc["escalate_rate"],
                "mean_dv_executed": mc["mean_dv_executed"],
            })

    df_base_20 = pd.DataFrame(base_seed_rows)
    df_base_20.to_parquet(out_dir / f"phase3_baselines_20seed_{envelope.name}.parquet", index=False)

    # ---------------- PART B: Onboard-Observable Shift Indicators (R0-R6) ----------------
    regimes = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
    print(
        f"\n=== Phase 3 Part B: Onboard Shift Indicators ({envelope.name}, "
        f"{n_shift_per_regime}/regime across R0-R6, {n_cal_seeds} cal seeds) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    reg_data: dict[str, dict[str, np.ndarray]] = {}
    for r_idx, reg in enumerate(regimes):
        tasks_b = [
            (i, reg, seed_base + 10_000 + r_idx * 5_000 + i, envelope, str(model_path))
            for i in range(n_shift_per_regime)
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res_b = list(ex.map(_shift_worker, tasks_b, chunksize=16))
        reg_data[reg] = {
            "phat_A": np.array([r["phat_A"] for r in res_b], dtype=np.float64),
            "u_A": np.array([r["u_A"] for r in res_b], dtype=np.int64),
            "dv_A": np.array([r["dv_A"] for r in res_b], dtype=np.float64),
            "u_E": np.array([r["u_E"] for r in res_b], dtype=np.int64),
            "dv_E": np.array([r["dv_E"] for r in res_b], dtype=np.float64),
            "X_cdm": np.vstack([r["x_cdm"] for r in res_b]),
            "Z_onb": np.vstack([r["z_onboard"] for r in res_b]),
        }
    t_part_b = time.perf_counter() - t0
    print(
        f"Part B scenario evaluation finished in {t_part_b:.1f}s "
        f"({len(regimes) * n_shift_per_regime / t_part_b:.1f} scen/s)",
        flush=True,
    )

    n_cal_s = n_shift_per_regime // 2
    shift_seed_rows = []
    det_summary: dict[str, dict[str, float]] = {}

    # Evaluate onboard shift detector AUROC & flag rate (fit on first half of R0, test on second half of R0-R6)
    det_ref = OnboardShiftDetector.fit(reg_data["R0"]["Z_onb"][:n_cal_s])
    scores_r0_te = det_ref.score(reg_data["R0"]["Z_onb"][n_cal_s:])
    for reg in regimes:
        sc_te = det_ref.score(reg_data[reg]["Z_onb"][n_cal_s:])
        det_summary[reg] = {
            "flag_rate_95": float(det_ref.detect_shift(reg_data[reg]["Z_onb"][n_cal_s:], "95").mean()),
            "flag_rate_99": float(det_ref.detect_shift(reg_data[reg]["Z_onb"][n_cal_s:], "99").mean()),
            "auroc_vs_R0": 0.5 if reg == "R0" else _auroc(scores_r0_te, sc_te),
            "median_score": float(np.median(sc_te)),
        }

    alpha_shift = 0.02
    for s_idx in range(n_cal_seeds):
        perm0 = np.random.default_rng(920_000 + s_idx).permutation(n_shift_per_regime)
        c0, t0_idx = perm0[:n_cal_s], perm0[n_cal_s:]

        phat_r0_cal = reg_data["R0"]["phat_A"][c0]
        u_r0_cal = reg_data["R0"]["u_A"][c0]
        X_r0_cal = reg_data["R0"]["X_cdm"][c0]
        Z_r0_cal = reg_data["R0"]["Z_onb"][c0]
        XZ_r0_cal = np.hstack([X_r0_cal, Z_r0_cal])

        lam_r0 = crc_lambda(phat_r0_cal, u_r0_cal, alpha=alpha_shift, lams=lams)
        det = OnboardShiftDetector.fit(Z_r0_cal)

        for reg in regimes:
            perm_r = np.random.default_rng(930_000 + s_idx * 10 + regimes.index(reg)).permutation(n_shift_per_regime)
            cr, tr = (c0, t0_idx) if reg == "R0" else (perm_r[:n_cal_s], perm_r[n_cal_s:])

            phat_te = reg_data[reg]["phat_A"][tr]
            u_te = reg_data[reg]["u_A"][tr]
            u_E_te = reg_data[reg]["u_E"][tr]
            dv_A_te = reg_data[reg]["dv_A"][tr]
            dv_E_te = reg_data[reg]["dv_E"][tr]
            X_te = reg_data[reg]["X_cdm"][tr]
            Z_te = reg_data[reg]["Z_onb"][tr]
            XZ_te = np.hstack([X_te, Z_te])

            # 1. Unadjusted R0-CRC
            # 2. CDM-only Weighted CRC (cannot see force-model shift)
            w_cdm = _estimate_density_ratios(X_r0_cal, X_te)
            lam_w_cdm = weighted_crc_lambda(phat_r0_cal, u_r0_cal, weights=w_cdm, alpha=alpha_shift, lams=lams)

            # 3. Onboard-Observable Weighted CRC (CDM + 1-orbit OD residual)
            w_onb = _estimate_density_ratios(XZ_r0_cal, XZ_te)
            lam_w_onb = weighted_crc_lambda(phat_r0_cal, u_r0_cal, weights=w_onb, alpha=alpha_shift, lams=lams)

            # 4. Onboard Shift-Adaptive Gate (99% and 95% nominal alarm thresholds; zero oracle labels)
            flagged_99 = det.detect_shift(Z_te, level="99")
            flagged_95 = det.detect_shift(Z_te, level="95")

            # 5. Oracle Mondrian CRC (reference only, except R6 which is held-out)
            lam_mon = (
                crc_lambda(reg_data[reg]["phat_A"][cr], reg_data[reg]["u_A"][cr], alpha=alpha_shift, lams=lams)
                if reg != "R6"
                else float(np.nan)
            )

            methods = [
                ("Unadjusted_R0_CRC", np.isfinite(phat_te) & ((phat_te + lam_r0) <= -4.0)),
                ("Weighted_CDM_Only", np.isfinite(phat_te) & ((phat_te + lam_w_cdm) <= -4.0)),
                ("Weighted_Onboard_OD", np.isfinite(phat_te) & ((phat_te + lam_w_onb) <= -4.0)),
                ("Onboard_Shift_Adaptive", (~flagged_99) & np.isfinite(phat_te) & ((phat_te + lam_r0) <= -4.0)),
                ("Onboard_Shift_Adaptive_95", (~flagged_95) & np.isfinite(phat_te) & ((phat_te + lam_r0) <= -4.0)),
            ]
            if not np.isnan(lam_mon):
                methods.append(("Oracle_Mondrian_CRC", np.isfinite(phat_te) & ((phat_te + lam_mon) <= -4.0)))

            for m_name, acc in methods:
                u_gated = acc & (u_te == 1)
                u_tot = u_gated | ((~acc) & (u_E_te == 1))
                dv_exec = np.where(acc, dv_A_te, dv_E_te)
                shift_seed_rows.append({
                    "envelope": envelope.name, "cal_seed": s_idx, "regime": reg, "alpha": alpha_shift,
                    "method": m_name,
                    "gated_joint_risk": float(u_gated.mean()),
                    "total_executed_risk": float(u_tot.mean()),
                    "accept_rate": float(acc.mean()),
                    "mean_dv_executed": float(dv_exec.mean()),
                })

    df_shift_20 = pd.DataFrame(shift_seed_rows)
    df_shift_20.to_parquet(out_dir / f"phase3_shift_onboard_20seed_{envelope.name}.parquet", index=False)

    # Print concise summaries with 90% [p05, p95] intervals across 20 calibration seeds
    print(f"\n--- Part A Summary (20 cal seeds, envelope={envelope.name}) ---", flush=True)
    summary_a = {}
    for (method, alpha), grp in df_base_20.groupby(["method", "alpha"], dropna=False):
        key = f"{method}" if pd.isna(alpha) else f"{method}_a{alpha}"
        s = {
            "gated_risk": _summarize_20seeds(grp["gated_joint_risk"].to_numpy()),
            "total_risk": _summarize_20seeds(grp["total_executed_risk"].to_numpy()),
            "accept_A_rate": _summarize_20seeds(grp["accept_A_rate"].to_numpy()),
            "escalate_rate": _summarize_20seeds(grp["escalate_rate"].to_numpy()),
            "mean_dv": _summarize_20seeds(grp["mean_dv_executed"].to_numpy()),
        }
        summary_a[key] = s
        print(
            f"{key:24s} | gated={s['gated_risk']['mean']:.4f} | "
            f"total={s['total_risk']['mean']:.4f} [{s['total_risk']['p05']:.4f},{s['total_risk']['p95']:.4f}] | "
            f"accA={s['accept_A_rate']['mean']:.3f} esc={s['escalate_rate']['mean']:.3f} | "
            f"dv={s['mean_dv']['mean']:.4f} [{s['mean_dv']['p05']:.4f},{s['mean_dv']['p95']:.4f}] m/s",
            flush=True,
        )

    print(f"\n--- Part B Onboard Shift Detector (no oracle regime label) ---", flush=True)
    for reg, d in det_summary.items():
        print(
            f"{reg} | flag@95%={100*d['flag_rate_95']:5.1f}% | flag@99%={100*d['flag_rate_99']:5.1f}% | "
            f"AUROC={d['auroc_vs_R0']:.3f} | med_score={d['median_score']:.2f}",
            flush=True,
        )

    print(f"\n--- Part B Shift Gate Comparison (alpha={alpha_shift}, 20 cal seeds) ---", flush=True)
    summary_b = {}
    for (reg, method), grp in df_shift_20.groupby(["regime", "method"]):
        s = {
            "gated_risk": _summarize_20seeds(grp["gated_joint_risk"].to_numpy()),
            "total_risk": _summarize_20seeds(grp["total_executed_risk"].to_numpy()),
            "accept_rate": _summarize_20seeds(grp["accept_rate"].to_numpy()),
            "mean_dv": _summarize_20seeds(grp["mean_dv_executed"].to_numpy()),
        }
        summary_b[f"{reg}_{method}"] = s
        if reg in ("R0", "R2", "R5", "R6"):
            print(
                f"{reg} {method:24s} | gated={s['gated_risk']['mean']:.4f} [{s['gated_risk']['p05']:.4f},{s['gated_risk']['p95']:.4f}] | "
                f"total={s['total_risk']['mean']:.4f} | acc={s['accept_rate']['mean']:.3f} | dv={s['mean_dv']['mean']:.4f}",
                flush=True,
            )

    total_elapsed = time.perf_counter() - t_all
    out = {
        "envelope": envelope.name,
        "n_base_pool": n_base_pool,
        "n_shift_per_regime": n_shift_per_regime,
        "n_cal_seeds": n_cal_seeds,
        "elapsed_s": total_elapsed,
        "part_a_s": t_part_a,
        "part_b_s": t_part_b,
        "detector": det_summary,
        "part_a": summary_a,
        "part_b": summary_b,
    }
    with open(out_dir / f"phase3_summary_{envelope.name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase 3 pilot completed in {total_elapsed:.1f}s -> {out_dir / f'phase3_summary_{envelope.name}.json'}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-base-pool", type=int, default=800)
    parser.add_argument("--n-shift-per-regime", type=int, default=300)
    parser.add_argument("--n-cal-seeds", type=int, default=20)
    parser.add_argument("--envelope", choices=["locked_spec", "narrow_sensitivity"], default="locked_spec")
    parser.add_argument("--missed-burn-prob", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    run_phase3(
        n_base_pool=args.n_base_pool,
        n_shift_per_regime=args.n_shift_per_regime,
        n_cal_seeds=args.n_cal_seeds,
        envelope_mode=args.envelope,
        missed_burn_prob=args.missed_burn_prob,
        workers=args.workers,
    )
