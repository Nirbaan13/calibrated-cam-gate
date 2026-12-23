"""Validate 2D encounter-plane reference Pc against 3D linear Monte Carlo on >=1,000 cases.

Stratifies across:
  - nominal_kelvins (800 cases): full ESA Kelvins relative-velocity distribution (~1-15 km/s)
  - low_vrel (250 cases): explicitly constructed low relative-velocity encounters (50-1,000 m/s)
    to quantify where the short-encounter 2D B-plane approximation remains valid vs. degrades.

Saves per-case results to results/validation_2d_vs_3d_mc.parquet and summary to JSON.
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

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast, pc_3d_linear_montecarlo
from sim.constants import R_EARTH
from sim.covariance import propagate_covariance_numeric
from sim.propagators import coe_to_rv, rtn_matrix
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS


def _rtn_to_eci_cov6(cov_rtn: np.ndarray, state: np.ndarray) -> np.ndarray:
    Q = rtn_matrix(state)
    T = np.zeros((6, 6), dtype=np.float64)
    T[:3, :3] = Q.T
    T[3:, 3:] = Q.T
    return T @ cov_rtn @ T.T


def _eval_nominal_case(args):
    i, seed, n_mc = args
    rng = np.random.default_rng(seed)
    sc = generate_leo_conjunction(f"mc3d_nom_{i:04d}", rng=rng, regime_id="R0", split="val", force_seed=seed)
    sp, cp, _ = propagate_covariance_numeric(sc.state_p_t0, sc.cov_p_t0, sc.t_tca_nom, sc.force_model_p)
    ss, cs, _ = propagate_covariance_numeric(sc.state_s_t0, sc.cov_s_t0, sc.t_tca_nom, sc.force_model_s)

    mu_2d, cov_2d, _ = b_plane_projection(sp[:3], sp[3:], ss[:3], ss[3:], cp[:3, :3], cs[:3, :3])
    pc_2d = pc_2d_fast(mu_2d, cov_2d, sc.hbr)
    pc_3d, se_3d = pc_3d_linear_montecarlo(
        sp[:3], sp[3:], ss[:3], ss[3:], cp, cs, sc.hbr, n_samples=n_mc, seed=seed + 100_000
    )
    abs_err = abs(pc_2d - pc_3d)
    z_score = abs_err / max(se_3d, 1e-12)
    rel_err = abs_err / max(pc_3d, 1e-7)
    return {
        "scenario_id": sc.scenario_id,
        "stratum": "nominal_kelvins",
        "v_rel_km_s": float(np.linalg.norm(sp[3:] - ss[3:]) / 1e3),
        "pc_2d": pc_2d,
        "pc_3d_mc": pc_3d,
        "se_3d": se_3d,
        "abs_err": abs_err,
        "rel_err": rel_err,
        "z_score": z_score,
        "within_3sigma": bool(z_score <= 3.0),
    }


def _eval_low_vrel_case(args):
    """Construct a co-planar / near-co-planar low relative-velocity conjunction at TCA (50-1000 m/s)."""
    i, seed, n_mc = args
    rng = np.random.default_rng(seed)
    a = R_EARTH + float(rng.uniform(450e3, 850e3))
    e = float(rng.uniform(0.0, 0.015))
    inc = float(np.deg2rad(rng.uniform(40.0, 99.0)))
    raan = float(rng.uniform(0.0, 2.0 * np.pi))
    argp = float(rng.uniform(0.0, 2.0 * np.pi))
    nu = float(rng.uniform(0.0, 2.0 * np.pi))
    sp = coe_to_rv(a, e, inc, raan, argp, nu)
    Q = rtn_matrix(sp)

    # Low relative velocity in [50, 1000] m/s (log-uniform) along cross-track / radial-normal plane
    v_rel_mag = float(10.0 ** rng.uniform(np.log10(50.0), np.log10(1000.0)))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    v_rel_rtn = v_rel_mag * np.array([0.2 * np.cos(phi), 0.3 * np.sin(phi), np.sqrt(max(1.0 - 0.04 * np.cos(phi) ** 2 - 0.09 * np.sin(phi) ** 2, 0.01))])
    v_rel_rtn = v_rel_mag * (v_rel_rtn / np.linalg.norm(v_rel_rtn))

    # Miss vector perpendicular to v_rel_rtn so TCA is at t=0
    u_v = v_rel_rtn / np.linalg.norm(v_rel_rtn)
    e1 = np.array([1.0, 0.0, 0.0]) if abs(u_v[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(u_v, e1); b1 /= np.linalg.norm(b1)
    b2 = np.cross(u_v, b1)
    miss_mag = float(rng.uniform(10.0, 350.0))
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    miss_rtn = miss_mag * (np.cos(theta) * b1 + np.sin(theta) * b2)

    ss = np.empty(6, dtype=np.float64)
    ss[:3] = sp[:3] - Q.T @ miss_rtn
    ss[3:] = sp[3:] - Q.T @ v_rel_rtn

    # Realistic LEO covariances (position + velocity uncertainty so 3D velocity-error effects show up!)
    sig_p = np.array([15.0, 60.0, 15.0, 0.02, 0.05, 0.02])
    sig_s = np.array([40.0, 180.0, 40.0, 0.05, 0.15, 0.05])
    cp = _rtn_to_eci_cov6(np.diag(sig_p ** 2), sp)
    cs = _rtn_to_eci_cov6(np.diag(sig_s ** 2), ss)
    hbr = float(rng.uniform(10.0, 25.0))

    mu_2d, cov_2d, _ = b_plane_projection(sp[:3], sp[3:], ss[:3], ss[3:], cp[:3, :3], cs[:3, :3])
    pc_2d = pc_2d_fast(mu_2d, cov_2d, hbr)
    pc_3d, se_3d = pc_3d_linear_montecarlo(
        sp[:3], sp[3:], ss[:3], ss[3:], cp, cs, hbr, n_samples=n_mc, seed=seed + 100_000
    )
    abs_err = abs(pc_2d - pc_3d)
    z_score = abs_err / max(se_3d, 1e-12)
    rel_err = abs_err / max(pc_3d, 1e-7)
    return {
        "scenario_id": f"mc3d_lowv_{i:04d}",
        "stratum": "low_vrel",
        "v_rel_km_s": float(v_rel_mag / 1e3),
        "pc_2d": pc_2d,
        "pc_3d_mc": pc_3d,
        "se_3d": se_3d,
        "abs_err": abs_err,
        "rel_err": rel_err,
        "z_score": z_score,
        "within_3sigma": bool(z_score <= 3.0),
    }


def run_3d_mc_validation(
    n_nominal: int = 800,
    n_low_vrel: int = 250,
    n_mc: int = 200_000,
    seed: int = SEED_BLOCKS["validate_3d_mc"][0],
    workers: int | None = None,
    out_dir: Path = Path("results"),
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers or max(1, min(os.cpu_count() or 1, 8))
    t0 = time.perf_counter()

    nom_tasks = [(i, seed + i, n_mc) for i in range(n_nominal)]
    low_tasks = [(i, seed + 10_000 + i, n_mc) for i in range(n_low_vrel)]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        nom_rows = list(ex.map(_eval_nominal_case, nom_tasks, chunksize=16))
        low_rows = list(ex.map(_eval_low_vrel_case, low_tasks, chunksize=16))

    df = pd.DataFrame(nom_rows + low_rows)
    se_null = np.sqrt(np.clip(df["pc_2d"] * (1.0 - df["pc_2d"]) / n_mc, 1e-16, None))
    df["z_null"] = np.abs(df["pc_2d"] - df["pc_3d_mc"]) / se_null
    df["consistent_3s"] = np.abs(df["pc_2d"] - df["pc_3d_mc"]) <= (3.0 * se_null + 3.0 / n_mc)
    df.to_parquet(out_dir / "validation_2d_vs_3d_mc.parquet", index=False)

    summary = {
        "n_total": int(len(df)),
        "n_nominal": n_nominal,
        "n_low_vrel": n_low_vrel,
        "n_mc_per_case": n_mc,
        "elapsed_s": float(time.perf_counter() - t0),
        "strata": {},
    }
    print(
        f"=== 2D Encounter-Plane vs 3D Linear MC Validation (n={len(df)}, {n_mc:,} draws/case, "
        f"{summary['elapsed_s']:.1f}s) ===",
        flush=True,
    )
    for label, mask in [
        ("nominal_kelvins", df["stratum"] == "nominal_kelvins"),
        ("low_vrel_all (<1 km/s)", df["stratum"] == "low_vrel"),
        ("low_vrel (<0.2 km/s)", (df["stratum"] == "low_vrel") & (df["v_rel_km_s"] < 0.2)),
        ("low_vrel (0.2-1.0 km/s)", (df["stratum"] == "low_vrel") & (df["v_rel_km_s"] >= 0.2)),
    ]:
        sub = df[mask]
        if len(sub) == 0:
            continue
        s = {
            "n": int(len(sub)),
            "consistent_3s_frac": float(sub["consistent_3s"].mean()),
            "median_z_null": float(sub["z_null"].median()),
            "p95_z_null": float(np.percentile(sub["z_null"], 95)),
            "median_abs_err": float(sub["abs_err"].median()),
            "p95_abs_err": float(np.percentile(sub["abs_err"], 95)),
            "max_abs_err": float(sub["abs_err"].max()),
        }
        summary["strata"][label] = s
        print(
            f"{label:24s} | n={s['n']:4d} | consistent 3σ={100*s['consistent_3s_frac']:5.1f}% | "
            f"med |z|={s['median_z_null']:.2f} p95 |z|={s['p95_z_null']:.2f} | "
            f"p95 |ΔPc|={s['p95_abs_err']:.2e} max |ΔPc|={s['max_abs_err']:.2e}",
            flush=True,
        )

    with open(out_dir / "validation_2d_vs_3d_mc.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-nominal", type=int, default=800)
    parser.add_argument("--n-low-vrel", type=int, default=250)
    parser.add_argument("--n-mc", type=int, default=200_000)
    args = parser.parse_args()
    run_3d_mc_validation(n_nominal=args.n_nominal, n_low_vrel=args.n_low_vrel, n_mc=args.n_mc)
