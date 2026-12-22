"""Phase 5: Parallel multi-stage cascade calibration (CRC, LTT, CVaR, Naive, No-G1 H4 ablation).

Follows Section 3.8 (disjoint splits cal_A, cal_B, cal_F, test) and caches expensive
reference evaluations Pc*(s, dv, omega) once per stage candidate.
"""

from __future__ import annotations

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
from gate.g0 import sanity_g0
from gate.g1 import indep_g1
from proposers.analytic import propose_analytic_tangential
from proposers.base import ScenarioFeatures
from proposers.nn import SupervisedMLPProposer
from proposers.polynomial import solve_cam_recursive_poly
from proposers.rl import PPOProposer
from sim.faults import FaultEnvelope, sample_fault
from sim.propagators import regime_force_model
from sim.scenarios import ConjunctionScenario


def _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed):
    rng = np.random.default_rng(int(seed))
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
        force_model_p=regime_force_model(str(regime_id), rng=rng),
        force_model_s=regime_force_model(str(regime_id), rng=rng),
    )


def _eval_fallback_worker(args):
    state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed, envelope = args
    sc = _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed)
    fault = sample_fault(envelope, np.random.default_rng(900000 + int(seed)))
    dv_f = propose_analytic_tangential(sc, target_log10_pc=-7.0, mode="j2_drag_cw")
    g0_f = sanity_g0(sc, dv_f)
    g1_f = indep_g1(sc, dv_f, mode="j2_stm") if g0_f else None
    phat_f = g1_f.runtime.log10_pc_hat if (g0_f and g1_f and g1_f.passed) else 0.0
    ref_f = evaluate_reference_pc(sc, dv_f, fault=fault)
    return phat_f, ref_f.log10_pc, ref_f.unsafe, float(np.linalg.norm(dv_f))


def _eval_ab_worker(args):
    (
        state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed,
        dv_a, self_lp, envelope
    ) = args
    sc = _make_scenario(state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, regime_id, sc_id, split, seed)
    fault = sample_fault(envelope, np.random.default_rng(900000 + int(seed)))

    # Stage A
    g0_a = sanity_g0(sc, dv_a)
    g1_a = indep_g1(sc, dv_a, mode="j2_stm") if g0_a else None
    phat_a = g1_a.runtime.log10_pc_hat if (g0_a and g1_a and g1_a.passed) else 0.0
    ref_a = evaluate_reference_pc(sc, dv_a, fault=fault)

    # Stage B (deterministic-cap refiner targeting -6.5 for strong fault margin)
    if phat_a <= -6.5:
        phat_b, pstar_b, u_b, dv_b_norm = phat_a, ref_a.log10_pc, ref_a.unsafe, float(np.linalg.norm(dv_a))
    else:
        opt_b = solve_cam_recursive_poly(sc, dv_init=dv_a, target_log10_pc=-6.5, iter_cap=6)
        dv_b = opt_b.dv
        g0_b = sanity_g0(sc, dv_b)
        g1_b = indep_g1(sc, dv_b, mode="j2_stm") if g0_b else None
        phat_b = g1_b.runtime.log10_pc_hat if (g0_b and g1_b and g1_b.passed) else 0.0
        ref_b = evaluate_reference_pc(sc, dv_b, fault=fault)
        pstar_b, u_b, dv_b_norm = ref_b.log10_pc, ref_b.unsafe, float(np.linalg.norm(dv_b))

    return (
        phat_a, ref_a.log10_pc, ref_a.unsafe, float(self_lp), float(np.linalg.norm(dv_a)),
        phat_b, pstar_b, u_b, dv_b_norm,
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
    alpha_single: float = 0.01,
    alpha_cascade: float = 0.02,
) -> pd.DataFrame:
    df = pd.read_parquet(dataset_pq)
    arr = np.load(dataset_npz, allow_pickle=True)
    p1 = SupervisedMLPProposer.load(model_dir / "p1_mlp.pt")
    p2 = PPOProposer.load(model_dir / "p2_ppo.pt")

    # Realistic LEO fault envelope with missed_burn_prob = 0.001 (below alpha stages)
    envelope = FaultEnvelope(
        scale_min=0.85,
        scale_max=1.15,
        pointing_deg_min=0.5,
        pointing_deg_max=5.0,
        delay_s_min=0.0,
        delay_s_max=60.0,
        missed_burn_prob=0.001,
        cov_scale_min=0.7,
        cov_scale_max=1.8,
    )

    eval_mask = df["split"].isin(["cal_A", "cal_B", "cal_F", "test"]).to_numpy()
    eval_indices = np.where(eval_mask)[0]
    splits = df["split"].to_numpy()[eval_indices]
    m_calA = splits == "cal_A"
    m_calB = splits == "cal_B"
    m_calF = splits == "cal_F"
    m_test = splits == "test"

    n_workers = max(1, min(os.cpu_count() or 1, 4))
    lams = default_lambda_grid(6.0, 601)
    ltt_grid = np.linspace(0.0, 6.0, 61)
    log_plim = -4.0

    cache_dir = Path("results/cache_phase5")
    cache_dir.mkdir(parents=True, exist_ok=True)
    fb_cache = cache_dir / "stage_F.npz"

    if fb_cache.exists():
        fb_npz = np.load(fb_cache)
        phat_F, pstar_F, u_F, dv_F = fb_npz["phat_F"], fb_npz["pstar_F"], fb_npz["u_F"], fb_npz["dv_F"]
        print(f"Loaded cached Stage F ({len(eval_indices)} scenarios)", flush=True)
    else:
        t0 = time.perf_counter()
        fb_tasks = [
            (
                arr["state_p"][i], arr["state_s"][i], arr["cov_p"][i], arr["cov_s"][i],
                df.iloc[i]["t_tca_nom"], df.iloc[i]["hbr"], df.iloc[i]["dv_max"], df.iloc[i]["p_lim"],
                df.iloc[i]["regime_id"], df.iloc[i]["scenario_id"], df.iloc[i]["split"], df.iloc[i]["seed"],
                envelope,
            )
            for i in eval_indices
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            fb_res = list(ex.map(_eval_fallback_worker, fb_tasks, chunksize=32))
        phat_F = np.array([r[0] for r in fb_res])
        pstar_F = np.array([r[1] for r in fb_res])
        u_F = np.array([r[2] for r in fb_res], dtype=np.int64)
        dv_F = np.array([r[3] for r in fb_res])
        np.savez_compressed(fb_cache, phat_F=phat_F, pstar_F=pstar_F, u_F=u_F, dv_F=dv_F)
        print(f"Precomputed & cached Stage F ({len(eval_indices)} scenarios) in {time.perf_counter()-t0:.1f}s", flush=True)

    alpha_A = 0.010
    alpha_B = 0.005
    alpha_F = 0.005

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
                    sc_dummy = ConjunctionScenario(
                        scenario_id="", split="", regime_id="R0",
                        state_p_t0=arr["state_p"][i], state_s_t0=arr["state_s"][i],
                        cov_p_t0=arr["cov_p"][i], cov_s_t0=arr["cov_s"][i],
                        t_tca_nom=float(df.iloc[i]["t_tca_nom"]), hbr=float(df.iloc[i]["hbr"]),
                        dv_max=float(df.iloc[i]["dv_max"]), p_lim=float(df.iloc[i]["p_lim"]),
                        force_model_p=regime_force_model("R0"), force_model_s=regime_force_model("R0"),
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
                    dv_a_list[k], self_lp_list[k], envelope,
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

        # 1. Single-stage gate comparison on cal_A -> test (alpha = 0.01)
        lam_crc = crc_lambda(phat_A[m_calA], u_A[m_calA], alpha=alpha_single, lams=lams, log_plim=log_plim)
        lam_ltt = ltt_binomial_lambda(phat_A[m_calA], u_A[m_calA], alpha=alpha_single, delta=0.1, grid=ltt_grid, log_plim=log_plim)
        lam_cvar = cvar_margin_lambda(phat_A[m_calA], pstar_A[m_calA], alpha=alpha_single)
        lam_rq = residual_quantile_lambda(phat_A[m_calA], pstar_A[m_calA], alpha=alpha_single)

        for gname, lam in [
            ("Naive (lam=0)", 0.0),
            ("Residual-Quantile", lam_rq),
            ("DRO-CVaR (Ryu)", lam_cvar),
            ("CRC (a=0.01)", lam_crc),
            ("LTT (a=0.01,d=0.1)", float(np.inf) if lam_ltt is None else lam_ltt),
        ]:
            m = evaluate_gate(phat_A[m_test], u_A[m_test], lam, log_plim=log_plim)
            summary_rows.append({
                "proposer": pname, "gate": gname, "lam": round(lam, 3) if np.isfinite(lam) else np.inf,
                "joint_risk": m["joint_risk"], "cond_risk": m["conditional_risk"],
                "accept_rate": m["accept_rate"], "safe_acc": m["safe_accept_rate"],
                "mean_dv": float(np.mean(dv_A[m_test])),
            })

        if pname == "P1_mlp":
            m_nog1 = evaluate_gate(self_lp_A[m_test], u_A[m_test], 0.0, log_plim=log_plim)
            summary_rows.append({
                "proposer": pname, "gate": "No-G1 (NN self-risk)", "lam": 0.0,
                "joint_risk": m_nog1["joint_risk"], "cond_risk": m_nog1["conditional_risk"],
                "accept_rate": m_nog1["accept_rate"], "safe_acc": m_nog1["safe_accept_rate"],
                "mean_dv": float(np.mean(dv_A[m_test])),
            })

        # 2. Full Cascade Calibration (disjoint cal_A, cal_B, cal_F; union bound <= 0.02)
        lam_A = crc_lambda(phat_A[m_calA], u_A[m_calA], alpha=alpha_A, lams=lams, log_plim=log_plim)
        rej_A_calB = (phat_A[m_calB] + lam_A) > log_plim
        phat_B_eff = np.where(rej_A_calB, phat_B[m_calB], 1e9)
        lam_B = crc_lambda(phat_B_eff, u_B[m_calB], alpha=alpha_B, lams=lams, log_plim=log_plim)

        rej_AB_calF = ((phat_A[m_calF] + lam_A) > log_plim) & ((phat_B[m_calF] + lam_B) > log_plim)
        phat_F_eff = np.where(rej_AB_calF, phat_F[m_calF], 1e9)
        lam_F = crc_lambda(phat_F_eff, u_F[m_calF], alpha=alpha_F, lams=lams, log_plim=log_plim)

        acc_A = (phat_A[m_test] + lam_A) <= log_plim
        acc_B = (~acc_A) & ((phat_B[m_test] + lam_B) <= log_plim)
        acc_F = (~acc_A) & (~acc_B) & ((phat_F[m_test] + lam_F) <= log_plim)
        esc = (~acc_A) & (~acc_B) & (~acc_F)

        deliv = acc_A | acc_B | acc_F
        unsafe_del = (acc_A & (u_A[m_test] == 1)) | (acc_B & (u_B[m_test] == 1)) | (acc_F & (u_F[m_test] == 1))
        dv_del = np.where(acc_A, dv_A[m_test], np.where(acc_B, dv_B[m_test], dv_F[m_test]))

        n_te = int(m_test.sum())
        m_del = int(deliv.sum())
        k_del = int(unsafe_del.sum())
        summary_rows.append({
            "proposer": pname,
            "gate": f"Cascade-CRC(a=0.02; A={lam_A:.2f},B={lam_B:.2f},F={lam_F:.2f})",
            "lam": round(lam_A, 3) if np.isfinite(lam_A) else np.inf,
            "joint_risk": k_del / n_te,
            "cond_risk": k_del / m_del if m_del > 0 else 0.0,
            "accept_rate": m_del / n_te,
            "safe_acc": float(acc_A.mean()),
            "mean_dv": float(np.mean(dv_del)),
        })
        print(
            f"[{pname:11s}] {time.perf_counter()-t0:.1f}s | "
            f"A={acc_A.mean():.2f} B={acc_B.mean():.2f} F={acc_F.mean():.2f} Esc={esc.mean():.2f} | "
            f"Cascade joint={k_del/n_te:.4f} (<=0.02) | Single-CRC joint={evaluate_gate(phat_A[m_test], u_A[m_test], lam_crc)['joint_risk']:.4f} (<=0.01)",
            flush=True,
        )

    res_df = pd.DataFrame(summary_rows)
    if len(proposers) == 4:
        res_df.to_parquet(Path("results/phase5_summary_R0.parquet"), index=False)
        print("\n=== Phase 5 Summary Table (R0, n_test=1000) ===", flush=True)
        print(res_df.to_string(index=False), flush=True)
    return res_df


if __name__ == "__main__":
    import sys
    props = tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("P1_mlp", "P2_ppo", "P3_poly", "P4_analytic")
    run_phase5(proposers=props)
