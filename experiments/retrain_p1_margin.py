"""Retrain P1_mlp on -6.5 log10 Pc targets so Stage A passes fault-calibrated gates directly."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from proposers.nn import train_supervised_mlp
from proposers.polynomial import solve_cam_recursive_poly
from sim.propagators import regime_force_model
from sim.scenarios import ConjunctionScenario


def _label_worker(args):
    state_p, state_s, cov_p, cov_s, t_tca, hbr, dv_max, p_lim, sc_id, split, seed, Q0, target_lp = args
    rng = np.random.default_rng(int(seed))
    sc = ConjunctionScenario(
        scenario_id=str(sc_id),
        split=str(split),
        regime_id="R0",
        state_p_t0=state_p,
        state_s_t0=state_s,
        cov_p_t0=cov_p,
        cov_s_t0=cov_s,
        t_tca_nom=float(t_tca),
        hbr=float(hbr),
        dv_max=float(dv_max),
        p_lim=float(p_lim),
        force_model_p=regime_force_model("R0", rng=rng),
        force_model_s=regime_force_model("R0", rng=rng),
    )
    opt = solve_cam_recursive_poly(sc, dv_init=None, target_log10_pc=target_lp, iter_cap=8)
    dv_rtn = Q0 @ opt.dv
    return dv_rtn, opt.log10_pc_hat, opt.converged


def retrain_p1(target_log10_pc: float = -6.5) -> None:
    df = pd.read_parquet("results/dataset_R0.parquet")
    arr = np.load("results/dataset_R0_arrays.npz", allow_pickle=True)

    tr_idx = np.where((df["split"] == "train").to_numpy())[0]
    va_idx = np.where((df["split"] == "val").to_numpy())[0]
    all_idx = np.concatenate([tr_idx, va_idx])

    tasks = [
        (
            arr["state_p"][i], arr["state_s"][i], arr["cov_p"][i], arr["cov_s"][i],
            df.iloc[i]["t_tca_nom"], df.iloc[i]["hbr"], df.iloc[i]["dv_max"], df.iloc[i]["p_lim"],
            df.iloc[i]["scenario_id"], df.iloc[i]["split"], df.iloc[i]["seed"], arr["Q0"][i], target_log10_pc,
        )
        for i in all_idx
    ]

    t0 = time.perf_counter()
    n_workers = max(1, min(os.cpu_count() or 1, 4))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_label_worker, tasks, chunksize=32))

    dv_rtn = np.stack([r[0] for r in res])
    log_pc = np.array([r[1] for r in res], dtype=np.float64)
    conv = np.array([r[2] for r in res], dtype=bool)
    print(
        f"Relabeled {len(all_idx)} scenarios at target={target_log10_pc} in {time.perf_counter()-t0:.1f}s | "
        f"P3 convergence={100*conv.mean():.1f}% | mean ||dv||={np.linalg.norm(dv_rtn, axis=1).mean():.4f} m/s",
        flush=True,
    )

    n_tr = len(tr_idx)
    X_tr, X_va = arr["feat"][tr_idx], arr["feat"][va_idx]
    p1, stats = train_supervised_mlp(
        X_tr, dv_rtn[:n_tr], log_pc[:n_tr], X_va, dv_rtn[n_tr:], epochs=120, lr=2e-3, seed=42
    )
    p1.save(Path("results/models/p1_mlp.pt"))
    print(f"Saved retrained P1_mlp (-6.5 target) -> results/models/p1_mlp.pt | {stats}", flush=True)


if __name__ == "__main__":
    retrain_p1(-6.5)
