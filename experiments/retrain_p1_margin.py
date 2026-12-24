"""Retrain P1_mlp on Kelvins-anchored scenarios with fault-aware 3D targets.

Uses strictly disjoint SEED_BLOCKS['train'] scenarios (zero overlap with calibration/test)
and declared-envelope covariance inflation (cov_inflate=1.5, dv_shrink=0.85, target=-16.0)
so Stage A produces realistic cm/s-scale maneuvers that pass fault-calibrated gates directly.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import time
import numpy as np

from proposers.base import extract_scenario_features
from proposers.nn import train_supervised_mlp
from proposers.polynomial import solve_cam_recursive_poly
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS


def _label_worker(args):
    i, seed, split, target_lp, cov_inflate, dv_shrink = args
    sc = generate_leo_conjunction(
        f"p1_tr_{i:05d}", rng=np.random.default_rng(seed), regime_id="R0", split=split, force_seed=seed
    )
    feats = extract_scenario_features(sc)
    sc_inf = replace(sc, cov_p_t0=sc.cov_p_t0 * cov_inflate, cov_s_t0=sc.cov_s_t0 * cov_inflate)
    opt = solve_cam_recursive_poly(sc_inf, dv_init=None, target_log10_pc=target_lp, iter_cap=8)
    dv_eci = opt.dv / max(dv_shrink, 1e-6)
    norm = float(np.linalg.norm(dv_eci))
    if norm > sc.dv_max:
        dv_eci = dv_eci * (sc.dv_max / norm)
    dv_rtn = feats.Q0_eci_to_rtn @ dv_eci
    return feats.x, dv_rtn, opt.log10_pc_hat, opt.converged


def retrain_p1(
    n_train: int = 2500,
    n_val: int = 500,
    target_log10_pc: float = -16.0,
    cov_inflate: float = 1.5,
    dv_shrink: float = 0.85,
) -> None:
    seed_base = SEED_BLOCKS["dataset_R0"][0]
    n_tot = n_train + n_val
    tasks = [
        (i, seed_base + i, "train" if i < n_train else "val", target_log10_pc, cov_inflate, dv_shrink)
        for i in range(n_tot)
    ]

    t0 = time.perf_counter()
    n_workers = max(1, min(os.cpu_count() or 1, 8))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(_label_worker, tasks, chunksize=32))

    X = np.stack([r[0] for r in res]).astype(np.float64)
    dv_rtn = np.stack([r[1] for r in res]).astype(np.float64)
    log_pc = np.array([r[2] for r in res], dtype=np.float64)
    conv = np.array([r[3] for r in res], dtype=bool)
    dv_norms = np.linalg.norm(dv_rtn, axis=1)
    print(
        f"Generated & labeled {n_tot} Kelvins scenarios (target={target_log10_pc}, cov={cov_inflate}x) in "
        f"{time.perf_counter()-t0:.1f}s | P3 conv={100*conv.mean():.1f}% | "
        f"mean ||dv||={dv_norms.mean():.4f} m/s (med={np.median(dv_norms):.4f} m/s)",
        flush=True,
    )

    p1, stats = train_supervised_mlp(
        X[:n_train], dv_rtn[:n_train], log_pc[:n_train],
        X[n_train:], dv_rtn[n_train:],
        epochs=160, lr=2e-3, seed=42,
    )
    out_path = Path("results/models/p1_mlp.pt")
    p1.save(out_path)
    print(f"Saved fault-aware P1_mlp -> {out_path} | {stats}", flush=True)


if __name__ == "__main__":
    retrain_p1()
