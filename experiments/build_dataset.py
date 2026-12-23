"""Phase 3: Generate event-grouped LEO conjunction dataset, label with P3, and verify T9 leakage.

Produces:
  - results/dataset_R0.parquet (scenario metadata, splits, P3 labels, optimizer convergence)
  - results/dataset_R0_arrays.npz (full states, covariances, 22D features, B-plane tensors)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from proposers.base import extract_scenario_features
from proposers.polynomial import solve_cam_recursive_poly
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS
from tests.t09_split_leakage import check_no_split_leakage


def _generate_one(args: tuple[int, str, str, int, float]) -> dict:
    idx, split, regime_id, seed, target_margin = args
    rng = np.random.default_rng(seed)
    sc_id = f"{regime_id}_{idx:06d}"
    sc = generate_leo_conjunction(sc_id, rng=rng, regime_id=regime_id, split=split, force_seed=seed)
    feats = extract_scenario_features(sc)

    target_lp = float(np.log10(sc.p_lim)) - target_margin
    t0 = time.perf_counter()
    opt = solve_cam_recursive_poly(sc, dv_init=None, target_log10_pc=target_lp, iter_cap=8)
    opt_ms = (time.perf_counter() - t0) * 1e3
    dv_rtn = feats.Q0_eci_to_rtn @ opt.dv

    return {
        "scenario_id": sc.scenario_id,
        "split": sc.split,
        "regime_id": sc.regime_id,
        "seed": seed,
        "t_tca_nom": sc.t_tca_nom,
        "hbr": sc.hbr,
        "dv_max": sc.dv_max,
        "p_lim": sc.p_lim,
        "log10_pc0": feats.log10_pc0,
        "p3_converged": bool(opt.converged),
        "p3_iters": int(opt.iterations),
        "p3_ms": float(opt_ms),
        "p3_log10_pc_hat": float(opt.log10_pc_hat),
        "p3_dv_norm": float(np.linalg.norm(opt.dv)),
        # Arrays stored separately in npz
        "_state_p": sc.state_p_t0,
        "_state_s": sc.state_s_t0,
        "_cov_p": sc.cov_p_t0,
        "_cov_s": sc.cov_s_t0,
        "_feat": feats.x,
        "_Q0": feats.Q0_eci_to_rtn,
        "_b0": feats.b0_2d,
        "_cov2d": feats.cov_2d,
        "_B_sens": feats.B_sens_rtn,
        "_dv_eci": opt.dv,
        "_dv_rtn": dv_rtn,
    }


def build_dataset(
    regime_id: str = "R0",
    n_train: int = 1200,
    n_val: int = 300,
    n_cal_a: int = 500,
    n_cal_b: int = 500,
    n_cal_f: int = 300,
    n_test: int = 1000,
    base_seed: int = SEED_BLOCKS["dataset_R0"][0],
    target_margin: float = 0.5,
    out_dir: Path = Path("results"),
) -> tuple[pd.DataFrame, Path]:
    """Generate disjoint splits in parallel, save Parquet + NPZ, and verify T9 leakage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split_counts = [
        ("train", n_train),
        ("val", n_val),
        ("cal_A", n_cal_a),
        ("cal_B", n_cal_b),
        ("cal_F", n_cal_f),
        ("test", n_test),
    ]
    tasks = []
    idx = 0
    for split, count in split_counts:
        for _ in range(count):
            tasks.append((idx, split, regime_id, base_seed + idx, target_margin))
            idx += 1

    t0 = time.perf_counter()
    n_workers = max(1, min(os.cpu_count() or 1, 4))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_generate_one, tasks, chunksize=16))
    elapsed = time.perf_counter() - t0

    meta_keys = [k for k in rows[0].keys() if not k.startswith("_")]
    df = pd.DataFrame([{k: r[k] for k in meta_keys} for r in rows])

    # Mandatory T9 split leakage test
    check_no_split_leakage(df, id_col="scenario_id", split_col="split")

    pq_path = out_dir / f"dataset_{regime_id}.parquet"
    npz_path = out_dir / f"dataset_{regime_id}_arrays.npz"
    df.to_parquet(pq_path, index=False)

    np.savez_compressed(
        npz_path,
        scenario_id=df["scenario_id"].to_numpy(),
        split=df["split"].to_numpy(),
        state_p=np.stack([r["_state_p"] for r in rows]),
        state_s=np.stack([r["_state_s"] for r in rows]),
        cov_p=np.stack([r["_cov_p"] for r in rows]),
        cov_s=np.stack([r["_cov_s"] for r in rows]),
        feat=np.stack([r["_feat"] for r in rows]),
        Q0=np.stack([r["_Q0"] for r in rows]),
        b0=np.stack([r["_b0"] for r in rows]),
        cov2d=np.stack([r["_cov2d"] for r in rows]),
        B_sens=np.stack([r["_B_sens"] for r in rows]),
        dv_eci=np.stack([r["_dv_eci"] for r in rows]),
        dv_rtn=np.stack([r["_dv_rtn"] for r in rows]),
        hbr=df["hbr"].to_numpy(dtype=np.float64),
        t_tca_nom=df["t_tca_nom"].to_numpy(dtype=np.float64),
        p3_log10_pc_hat=df["p3_log10_pc_hat"].to_numpy(dtype=np.float64),
    )

    conv_rate = float(df["p3_converged"].mean())
    print(
        f"Built {len(df)} scenarios ({regime_id}) in {elapsed:.1f}s using {n_workers} workers | "
        f"P3 convergence: {100*conv_rate:.2f}% | mean iters: {df['p3_iters'].mean():.2f} | "
        f"T9 leakage test: PASSED",
        flush=True,
    )
    return df, pq_path


if __name__ == "__main__":
    build_dataset()
