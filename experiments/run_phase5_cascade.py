"""Multi-stage cascade calibration and evaluation using the single unified `gate.cascade` pipeline.

Fixes applied in Phase 2:
  - Uses `locked_fault_envelope()` by default (narrow envelope only via explicit `--envelope narrow_sensitivity`).
  - Evaluates Stage A, B, F, and Escalation (`max_risk_reduction`) via the exact functions in `gate/cascade.py`.
  - Encodes failed G0/G1 checks as `+np.inf` (never `0.0`).
  - Counts EVERY executed burn, including escalations, in `total_executed_risk` and `mean_dv_executed`.
  - Uses `sample_regime_force_models(regime_id, seed)` so reconstructed force models match generation.
  - Saves calibrated `(lam_A, lam_B, lam_F)` to `results/calibrated_lambdas_<envelope>.json` for latency scripts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from evaluators.reference_pc import evaluate_reference_pc
from gate.calibrate_crc import crc_lambda, default_lambda_grid, evaluate_gate
from gate.calibrate_cvar import cvar_margin_lambda, residual_quantile_lambda
from gate.calibrate_ltt import ltt_binomial_lambda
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
from proposers.base import ScenarioFeatures
from proposers.nn import SupervisedMLPProposer
from proposers.polynomial import solve_cam_recursive_poly
from proposers.rl import PPOProposer
from sim.faults import FaultEnvelope, locked_fault_envelope, narrow_sensitivity_envelope, sample_fault
from sim.scenarios import ConjunctionScenario, sample_regime_force_models


def _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed):
    fm_p, fm_s = sample_regime_force_models(str(regime_id), int(seed))
    return ConjunctionScenario(
        scenario_id=str(sc_id),
        split=str(split),
        regime_id=str(regime_id),
        state_p_t0=state_p,
        state_s_t0=state_s,
        cov_p_t0=cov_p,
        cov_s_t0=cov_s,
        t_tca_nom=float(t_tca),
        hbr=float(hbr),
        dv_max=float(dv_max),
        p_lim=float(p_lim),
        force_model_p=fm_p,
        force_model_s=fm_s,
    )


def _eval_fallback_and_escalate_worker(args):
    state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed, envelope, cfg = args
    sc = _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed)
    fault = sample_fault(envelope, np.random.default_rng(900000 + int(seed)))

    # Stage F (lambda-independent fallback from gate.cascade)
    dv_f = default_fallback(sc, cfg)
    _, phat_f = check_stage(sc, dv_f, mode=cfg.runtime_mode)
    ref_f = evaluate_reference_pc(sc, dv_f, fault=fault)

    # Escalate (max_risk_reduction from gate.cascade) — MUST be evaluated for total executed risk
    dv_e = max_risk_reduction(sc, mode=cfg.runtime_mode)
    _, phat_e = check_stage(sc, dv_e, mode=cfg.runtime_mode)
    ref_e = evaluate_reference_pc(sc, dv_e, fault=fault)

    return (
        phat_f, ref_f.log10_pc, ref_f.unsafe, float(np.linalg.norm(dv_f)),
        phat_e, ref_e.log10_pc, ref_e.unsafe, float(np.linalg.norm(dv_e)),
    )


def _eval_ab_worker(args):
    (
        state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed,
        dv_a, self_lp, envelope, cfg
    ) = args
    sc = _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed)
    fault = sample_fault(envelope, np.random.default_rng(900000 + int(seed)))

    # Stage A
    _, phat_a = check_stage(sc, dv_a, mode=cfg.runtime_mode)
    ref_a = evaluate_reference_pc(sc, dv_a, fault=fault)

    # Stage B — calls the exact same default_refiner() as gate.cascade.decide() (no shortcut)
    dv_b = default_refiner(sc, dv_a, cfg.iter_cap, cfg)
    _, phat_b = check_stage(sc, dv_b, mode=cfg.runtime_mode)
    ref_b = evaluate_reference_pc(sc, dv_b, fault=fault)

    return (
        phat_a, ref_a.log10_pc, ref_a.unsafe, float(self_lp), float(np.linalg.norm(dv_a)),
        phat_b, ref_b.log10_pc, ref_b.unsafe, float(np.linalg.norm(dv_b)),
    )


def _propose_p3_p4_worker(args):
    state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed, pname = args
    sc = _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed)
    if pname == "P3_poly":
        return solve_cam_recursive_poly(sc, dv_init=None, target_log10_pc=-5.5, iter_cap=6).dv
    return propose_analytic_tangential(sc, target_log10_pc=-5.5, mode="j2_drag_cw")


def run_phase5(
    dataset_pq: Path = Path("results/dataset_R0.parquet"),
    dataset_npz: Path = Path("results/dataset_R0_arrays.npz"),
    model_dir: Path = Path("results/models"),
    proposers: tuple[str, ...] = ("P1_mlp", "P2_ppo", "P3_poly", "P4_analytic"),
    envelope: FaultEnvelope | None = None,
    alpha_single: float = 0.01,
    alpha_cascade: float = 0.02,
    cfg: CascadeConfig | None = None,
) -> pd.DataFrame:
    if envelope is None:
        envelope = locked_fault_envelope()
    if cfg is None:
        cfg = CascadeConfig()

    df = pd.read_parquet(dataset_pq)
    arr = np.load(dataset_npz, allow_pickle=True)
    p1 = SupervisedMLPProposer.load(model_dir / "p1_mlp.pt")
    p2 = PPOProposer.load(model_dir / "p2_ppo.pt")

    eval_mask = df["split"].isin(["cal_A", "cal_B", "cal_F", "test"]).to_numpy()
    eval_indices = np.where(eval_mask)[0]
    splits = df["split"].to_numpy()[eval_indices]
    m_calA = splits == "cal_A"
    m_calB = splits == "cal_B"
    m_calF = splits == "cal_F"
    m_test = splits == "test"

    n_workers = max(1, min(os.cpu_count() or 1, 4))
    lams = default_lambda_grid(12.0, 1201)
    ltt_grid = np.linspace(0.0, 12.0, 41)
    log_plim = -4.0

    cache_dir = Path("results") / f"cache_cascade_{envelope.name}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fe_cache = cache_dir / "stage_FE.npz"

    if fe_cache.exists():
        fe_npz = np.load(fe_cache)
        phat_F, pstar_F, u_F, dv_F = fe_npz["phat_F"], fe_npz["pstar_F"], fe_npz["u_F"], fe_npz["dv_F"]
        phat_E, pstar_E, u_E, dv_E = fe_npz["phat_E"], fe_npz["pstar_E"], fe_npz["u_E"], fe_npz["dv_E"]
        print(f"Loaded cached Stage F+E ({envelope.name}, {len(eval_indices)} scenarios)", flush=True)
    else:
        t0 = time.perf_counter()
        fe_tasks = [
            (
                arr["state_p"][i], arr["state_s"][i], arr["cov_p"][i], arr["cov_s"][i],
                df.iloc[i]["t_tca_nom"], df.iloc[i]["hbr"], df.iloc[i]["dv_max"], df.iloc[i]["p_lim"],
                df.iloc[i]["regime_id"], df.iloc[i]["scenario_id"], df.iloc[i]["split"], df.iloc[i]["seed"],
                envelope, cfg,
            )
            for i in eval_indices
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            fe_res = list(ex.map(_eval_fallback_and_escalate_worker, fe_tasks, chunksize=32))
        phat_F = np.array([r[0] for r in fe_res])
        pstar_F = np.array([r[1] for r in fe_res])
        u_F = np.array([r[2] for r in fe_res], dtype=np.int64)
        dv_F = np.array([r[3] for r in fe_res])
        phat_E = np.array([r[4] for r in fe_res])
        pstar_E = np.array([r[5] for r in fe_res])
        u_E = np.array([r[6] for r in fe_res], dtype=np.int64)
        dv_E = np.array([r[7] for r in fe_res])
        np.savez_compressed(
            fe_cache,
            phat_F=phat_F, pstar_F=pstar_F, u_F=u_F, dv_F=dv_F,
            phat_E=phat_E, pstar_E=pstar_E, u_E=u_E, dv_E=dv_E,
        )
        print(f"Precomputed & cached Stage F+E ({envelope.name}) in {time.perf_counter()-t0:.1f}s", flush=True)

    alpha_A = 0.50 * alpha_cascade
    alpha_B = 0.25 * alpha_cascade
    alpha_F = 0.25 * alpha_cascade

    calibrated_lambdas: dict[str, dict] = {
        "envelope": envelope.name,
        "alpha_single": alpha_single,
        "alpha_cascade": alpha_cascade,
        "config": {
            "runtime_mode": cfg.runtime_mode,
            "iter_cap": cfg.iter_cap,
            "refiner_target_log10_pc": cfg.refiner_target_log10_pc,
            "fallback_target_log10_pc": cfg.fallback_target_log10_pc,
            "fallback_search_mode": cfg.fallback_search_mode,
        },
        "proposers": {},
    }

    summary_rows = []
    for pname in proposers:
        p_cache = cache_dir / f"{pname}.npz"
        t0 = time.perf_counter()
        if p_cache.exists():
            pc = np.load(p_cache)
            phat_A, pstar_A, u_A, self_lp_A, dv_A = pc["phat_A"], pc["pstar_A"], pc["u_A"], pc["self_lp_A"], pc["dv_A"]
            phat_B, pstar_B, u_B, dv_B = pc["phat_B"], pc["pstar_B"], pc["u_B"], pc["dv_B"]
        else:
            dv_a_list = []
            self_lp_list = []
            if pname in ("P1_mlp", "P2_ppo"):
                for i in eval_indices:
                    feats = ScenarioFeatures(
                        x=arr["feat"][i], Q0_eci_to_rtn=arr["Q0"][i], b0_2d=arr["b0"][i],
                        cov_2d=arr["cov2d"][i], B_sens_rtn=arr["B_sens"][i], log10_pc0=float(df.iloc[i]["log10_pc0"]),
                    )
                    sc_dummy = _make_scenario(
                        arr["state_p"][i], arr["state_s"][i], arr["cov_p"][i], arr["cov_s"][i],
                        df.iloc[i]["t_tca_nom"], df.iloc[i]["hbr"], df.iloc[i]["dv_max"], df.iloc[i]["p_lim"],
                        df.iloc[i]["regime_id"], df.iloc[i]["scenario_id"], df.iloc[i]["split"], df.iloc[i]["seed"],
                    )
                    if pname == "P1_mlp":
                        dv_a, slp = p1.propose_with_self_risk(sc_dummy, feats=feats)
                        dv_a_list.append(dv_a)
                        self_lp_list.append(slp)
                    else:
                        dv_a_list.append(p2.propose(sc_dummy, feats=feats))
                        self_lp_list.append(np.nan)
            else:
                p_tasks = [
                    (
                        arr["state_p"][i], arr["state_s"][i], arr["cov_p"][i], arr["cov_s"][i],
                        df.iloc[i]["t_tca_nom"], df.iloc[i]["hbr"], df.iloc[i]["dv_max"], df.iloc[i]["p_lim"],
                        df.iloc[i]["regime_id"], df.iloc[i]["scenario_id"], df.iloc[i]["split"], df.iloc[i]["seed"],
                        pname,
                    )
                    for i in eval_indices
                ]
                with ProcessPoolExecutor(max_workers=n_workers) as ex:
                    dv_a_list = list(ex.map(_propose_p3_p4_worker, p_tasks, chunksize=32))
                self_lp_list = [np.nan] * len(eval_indices)

            ab_tasks = [
                (
                    arr["state_p"][i], arr["state_s"][i], arr["cov_p"][i], arr["cov_s"][i],
                    df.iloc[i]["t_tca_nom"], df.iloc[i]["hbr"], df.iloc[i]["dv_max"], df.iloc[i]["p_lim"],
                    df.iloc[i]["regime_id"], df.iloc[i]["scenario_id"], df.iloc[i]["split"], df.iloc[i]["seed"],
                    dv_a_list[k], self_lp_list[k], envelope, cfg,
                )
                for k, i in enumerate(eval_indices)
            ]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                ab_res = list(ex.map(_eval_ab_worker, ab_tasks, chunksize=32))

            phat_A = np.array([r[0] for r in ab_res])
            pstar_A = np.array([r[1] for r in ab_res])
            u_A = np.array([r[2] for r in ab_res], dtype=np.int64)
            self_lp_A = np.array([r[3] for r in ab_res])
            dv_A = np.array([r[4] for r in ab_res])
            phat_B = np.array([r[5] for r in ab_res])
            pstar_B = np.array([r[6] for r in ab_res])
            u_B = np.array([r[7] for r in ab_res], dtype=np.int64)
            dv_B = np.array([r[8] for r in ab_res])
            np.savez_compressed(
                p_cache,
                phat_A=phat_A, pstar_A=pstar_A, u_A=u_A, self_lp_A=self_lp_A, dv_A=dv_A,
                phat_B=phat_B, pstar_B=pstar_B, u_B=u_B, dv_B=dv_B,
            )

        # 1. Single-stage gate comparison on cal_A -> test
        lam_crc = crc_lambda(phat_A[m_calA], u_A[m_calA], alpha=alpha_single, lams=lams, log_plim=log_plim)
        lam_ltt = ltt_binomial_lambda(phat_A[m_calA], u_A[m_calA], alpha=alpha_single, delta=0.1, grid=ltt_grid, log_plim=log_plim)
        lam_cvar = cvar_margin_lambda(phat_A[m_calA], pstar_A[m_calA], alpha=alpha_single)
        lam_rq = residual_quantile_lambda(phat_A[m_calA], pstar_A[m_calA], alpha=alpha_single)

        for gname, lam in [
            ("Naive (lam=0)", 0.0),
            ("Residual-Quantile", lam_rq),
            ("DRO-CVaR", lam_cvar),
            (f"CRC (a={alpha_single})", lam_crc),
            (f"LTT (a={alpha_single},d=0.1)", float(np.inf) if lam_ltt is None else lam_ltt),
        ]:
            m = evaluate_gate(phat_A[m_test], u_A[m_test], lam, log_plim=log_plim)
            summary_rows.append({
                "envelope": envelope.name, "proposer": pname, "gate": gname,
                "lam_A": float(lam), "lam_B": np.nan, "lam_F": np.nan,
                "gated_joint_risk": m["joint_risk"], "gated_cond_risk": m["conditional_risk"],
                "total_executed_risk": m["joint_risk"], "escalate_rate": 1.0 - m["accept_rate"],
                "gated_delivery_rate": m["accept_rate"], "mean_dv_executed": float(np.mean(dv_A[m_test])),
            })

        if pname == "P1_mlp":
            m_nog1 = evaluate_gate(self_lp_A[m_test], u_A[m_test], 0.0, log_plim=log_plim)
            summary_rows.append({
                "envelope": envelope.name, "proposer": pname, "gate": "No-G1 (NN self-risk)",
                "lam_A": 0.0, "lam_B": np.nan, "lam_F": np.nan,
                "gated_joint_risk": m_nog1["joint_risk"], "gated_cond_risk": m_nog1["conditional_risk"],
                "total_executed_risk": m_nog1["joint_risk"], "escalate_rate": 1.0 - m_nog1["accept_rate"],
                "gated_delivery_rate": m_nog1["accept_rate"], "mean_dv_executed": float(np.mean(dv_A[m_test])),
            })

        # 2. Disjoint-split Cascade Calibration (cal_A, cal_B, cal_F)
        lam_A = crc_lambda(phat_A[m_calA], u_A[m_calA], alpha=alpha_A, lams=lams, log_plim=log_plim)
        rej_A_calB = ~(np.isfinite(phat_A[m_calB]) & ((phat_A[m_calB] + lam_A) <= log_plim))
        phat_B_eff = np.where(rej_A_calB, phat_B[m_calB], np.inf)
        lam_B = crc_lambda(phat_B_eff, u_B[m_calB], alpha=alpha_B, lams=lams, log_plim=log_plim)

        rej_A_calF = ~(np.isfinite(phat_A[m_calF]) & ((phat_A[m_calF] + lam_A) <= log_plim))
        rej_B_calF = ~(np.isfinite(phat_B[m_calF]) & ((phat_B[m_calF] + lam_B) <= log_plim))
        phat_F_eff = np.where(rej_A_calF & rej_B_calF, phat_F[m_calF], np.inf)
        lam_F = crc_lambda(phat_F_eff, u_F[m_calF], alpha=alpha_F, lams=lams, log_plim=log_plim)

        cm = compute_cascade_metrics(
            phat_A[m_test], phat_B[m_test], phat_F[m_test],
            u_A[m_test], u_B[m_test], u_F[m_test], u_E[m_test],
            dv_A[m_test], dv_B[m_test], dv_F[m_test], dv_E[m_test],
            lam_A=lam_A, lam_B=lam_B, lam_F=lam_F, log_plim=log_plim,
        )
        calibrated_lambdas["proposers"][pname] = {
            "lam_A": None if np.isinf(lam_A) else float(lam_A),
            "lam_B": None if np.isinf(lam_B) else float(lam_B),
            "lam_F": None if np.isinf(lam_F) else float(lam_F),
            "lam_single_crc": None if np.isinf(lam_crc) else float(lam_crc),
        }
        summary_rows.append({
            "envelope": envelope.name, "proposer": pname,
            "gate": f"Cascade-CRC (a={alpha_cascade})",
            "lam_A": float(lam_A), "lam_B": float(lam_B), "lam_F": float(lam_F),
            "gated_joint_risk": cm["gated_joint_risk"],
            "gated_cond_risk": cm["gated_cond_risk"],
            "total_executed_risk": cm["total_executed_risk"],
            "escalate_rate": cm["escalate_rate"],
            "gated_delivery_rate": cm["gated_delivery_rate"],
            "mean_dv_executed": cm["mean_dv_executed"],
        })
        print(
            f"[{pname:11s}] ({envelope.name}) {time.perf_counter()-t0:.1f}s | "
            f"A={cm['accept_A_rate']:.2f} B={cm['accept_B_rate']:.2f} F={cm['fallback_rate']:.2f} Esc={cm['escalate_rate']:.2f} | "
            f"gated_risk={cm['gated_joint_risk']:.4f} total_exec_risk={cm['total_executed_risk']:.4f} "
            f"mean_dv={cm['mean_dv_executed']:.4f}",
            flush=True,
        )

    res_df = pd.DataFrame(summary_rows)
    if len(proposers) == 4:
        out_pq = Path(f"results/cascade_summary_R0_{envelope.name}.parquet")
        res_df.to_parquet(out_pq, index=False)
        lam_path = save_calibrated_lambdas(Path(f"results/calibrated_lambdas_{envelope.name}.json"), calibrated_lambdas)
        print(f"Saved summary -> {out_pq} and calibrated lambdas -> {lam_path}", flush=True)
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified cascade calibration & evaluation")
    parser.add_argument("--envelope", choices=["locked_spec", "narrow_sensitivity"], default="locked_spec")
    parser.add_argument("--proposers", nargs="+", default=["P1_mlp", "P2_ppo", "P3_poly", "P4_analytic"])
    args = parser.parse_args()
    env = locked_fault_envelope() if args.envelope == "locked_spec" else narrow_sensitivity_envelope()
    run_phase5(proposers=tuple(args.proposers), envelope=env)
