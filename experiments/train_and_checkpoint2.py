"""Phase 4: Train P1 (Supervised MLP) and P2 (PPO/CMDP) proposers and run Checkpoint 2 benchmark.

Checkpoint 2 evaluates all 4 proposers (P1, P2, P3 cold-start, P4 analytic) on held-out `val`
scenarios, measuring:
  - Proposer inference latency (ms)
  - Refiner iterations needed to reach target log10 Pc
  - Total latency (mean, p95, p99)
  - Convergence/success rate and delta-v regret vs P3
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd

from evaluators.runtime_pc import evaluate_runtime_pc
from proposers.analytic import propose_analytic_tangential
from proposers.base import ScenarioFeatures
from proposers.nn import train_supervised_mlp
from proposers.polynomial import solve_cam_recursive_poly
from proposers.rl import train_ppo_cmdp
from sim.propagators import regime_force_model
from sim.scenarios import ConjunctionScenario


def _reconstruct_scenario(arr, df_row, idx: int) -> tuple[ConjunctionScenario, ScenarioFeatures]:
    rng = np.random.default_rng(int(df_row["seed"]))
    sc = ConjunctionScenario(
        scenario_id=str(df_row["scenario_id"]),
        split=str(df_row["split"]),
        regime_id=str(df_row["regime_id"]),
        state_p_t0=arr["state_p"][idx],
        state_s_t0=arr["state_s"][idx],
        cov_p_t0=arr["cov_p"][idx],
        cov_s_t0=arr["cov_s"][idx],
        t_tca_nom=float(df_row["t_tca_nom"]),
        hbr=float(df_row["hbr"]),
        dv_max=float(df_row["dv_max"]),
        p_lim=float(df_row["p_lim"]),
        force_model_p=regime_force_model(str(df_row["regime_id"]), rng=rng),
        force_model_s=regime_force_model(str(df_row["regime_id"]), rng=rng),
    )
    feats = ScenarioFeatures(
        x=arr["feat"][idx],
        Q0_eci_to_rtn=arr["Q0"][idx],
        b0_2d=arr["b0"][idx],
        cov_2d=arr["cov2d"][idx],
        B_sens_rtn=arr["B_sens"][idx],
        log10_pc0=float(df_row["log10_pc0"]),
    )
    return sc, feats


def run_phase4_and_checkpoint2(
    dataset_pq: Path = Path("results/dataset_R0.parquet"),
    dataset_npz: Path = Path("results/dataset_R0_arrays.npz"),
    model_dir: Path = Path("results/models"),
    n_eval: int = 200,
) -> dict:
    df = pd.read_parquet(dataset_pq)
    arr = np.load(dataset_npz, allow_pickle=True)

    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()

    X_tr = arr["feat"][tr_mask]
    Y_dv_tr = arr["dv_rtn"][tr_mask]
    Y_lp_tr = arr["p3_log10_pc_hat"][tr_mask]
    X_va = arr["feat"][va_mask]
    Y_dv_va = arr["dv_rtn"][va_mask]

    print(f"Training P1 (Supervised MLP) on {len(X_tr)} train / {len(X_va)} val...", flush=True)
    t0 = time.perf_counter()
    p1, p1_stats = train_supervised_mlp(X_tr, Y_dv_tr, Y_lp_tr, X_va, Y_dv_va, epochs=100, seed=42)
    p1.save(model_dir / "p1_mlp.pt")
    print(f"  P1 trained in {time.perf_counter()-t0:.1f}s | {p1_stats}", flush=True)

    print(f"Training P2 (PPO/CMDP) on {len(X_tr)} scenarios...", flush=True)
    t0 = time.perf_counter()
    p2, p2_stats = train_ppo_cmdp(
        X_tr,
        arr["b0"][tr_mask],
        arr["cov2d"][tr_mask],
        arr["B_sens"][tr_mask],
        arr["hbr"][tr_mask],
        target_log10_pc=-4.5,
        updates=200,
        seed=42,
    )
    p2.save(model_dir / "p2_ppo.pt")
    print(f"  P2 trained in {time.perf_counter()-t0:.1f}s | {p2_stats}", flush=True)

    # Checkpoint 2 benchmark on held-out `val` scenarios
    val_indices = np.where(va_mask)[0][:n_eval]
    target_lp = -4.5

    results = {}
    for name in ("P1_mlp_warm", "P2_ppo_warm", "P3_cold_poly", "P4_analytic"):
        prop_ms_list, ref_iters_list, total_ms_list, conv_list, dv_list, direct_ok = [], [], [], [], [], []
        for idx in val_indices:
            row = df.iloc[idx]
            sc, feats = _reconstruct_scenario(arr, row, int(idx))

            t_start = time.perf_counter()
            if name == "P1_mlp_warm":
                dv0 = p1.propose(sc, feats=feats)
                prop_ms = (time.perf_counter() - t_start) * 1e3
                # Check if direct proposal already passes target before calling refiner
                lp0 = evaluate_runtime_pc(sc, dv0, mode="j2_stm").log10_pc_hat
                if lp0 <= target_lp:
                    iters, conv, dv_final = 0, True, dv0
                    direct_ok.append(1)
                else:
                    opt = solve_cam_recursive_poly(sc, dv_init=dv0, target_log10_pc=target_lp, iter_cap=8)
                    iters, conv, dv_final = opt.iterations, opt.converged, opt.dv
                    direct_ok.append(0)
            elif name == "P2_ppo_warm":
                dv0 = p2.propose(sc, feats=feats)
                prop_ms = (time.perf_counter() - t_start) * 1e3
                lp0 = evaluate_runtime_pc(sc, dv0, mode="j2_stm").log10_pc_hat
                if lp0 <= target_lp:
                    iters, conv, dv_final = 0, True, dv0
                    direct_ok.append(1)
                else:
                    opt = solve_cam_recursive_poly(sc, dv_init=dv0, target_log10_pc=target_lp, iter_cap=8)
                    iters, conv, dv_final = opt.iterations, opt.converged, opt.dv
                    direct_ok.append(0)
            elif name == "P3_cold_poly":
                prop_ms = 0.0
                opt = solve_cam_recursive_poly(sc, dv_init=None, target_log10_pc=target_lp, iter_cap=8)
                iters, conv, dv_final = opt.iterations, opt.converged, opt.dv
                direct_ok.append(0)
            else:  # P4_analytic
                dv0 = propose_analytic_tangential(sc, target_log10_pc=target_lp, mode="j2_drag_cw")
                prop_ms = (time.perf_counter() - t_start) * 1e3
                lp0 = evaluate_runtime_pc(sc, dv0, mode="j2_stm").log10_pc_hat
                iters, conv, dv_final = 0, (lp0 <= target_lp), dv0
                direct_ok.append(int(conv))

            total_ms = (time.perf_counter() - t_start) * 1e3
            prop_ms_list.append(prop_ms)
            ref_iters_list.append(iters)
            total_ms_list.append(total_ms)
            conv_list.append(int(conv))
            dv_list.append(float(np.linalg.norm(dv_final)))

        results[name] = {
            "direct_accept_rate": float(np.mean(direct_ok)),
            "mean_refiner_iters": float(np.mean(ref_iters_list)),
            "prop_mean_ms": float(np.mean(prop_ms_list)),
            "total_mean_ms": float(np.mean(total_ms_list)),
            "total_p95_ms": float(np.percentile(total_ms_list, 95)),
            "total_p99_ms": float(np.percentile(total_ms_list, 99)),
            "success_rate": float(np.mean(conv_list)),
            "mean_dv_m_s": float(np.mean(dv_list)),
        }

    print("\n=== Checkpoint 2 Benchmark (val split, n=200, target log10 Pc <= -4.5) ===", flush=True)
    for k, v in results.items():
        print(
            f"{k:14s} | direct_ok={v['direct_accept_rate']:.3f} | "
            f"mean_iters={v['mean_refiner_iters']:.2f} | "
            f"lat mean={v['total_mean_ms']:.2f}ms p95={v['total_p95_ms']:.2f}ms p99={v['total_p99_ms']:.2f}ms | "
            f"succ={v['success_rate']:.3f} | mean_dv={v['mean_dv_m_s']:.4f} m/s",
            flush=True,
        )

    iter_reduction = 1.0 - (results["P1_mlp_warm"]["mean_refiner_iters"] / max(results["P3_cold_poly"]["mean_refiner_iters"], 1e-6))
    print(f"\nCheckpoint 2 P1 vs P3 refiner iteration reduction: {100*iter_reduction:.1f}% (bar: >= 30%)", flush=True)
    return results


if __name__ == "__main__":
    run_phase4_and_checkpoint2()
