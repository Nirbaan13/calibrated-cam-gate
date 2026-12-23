"""Validate 2D encounter-plane reference Pc against 3D linear Monte Carlo on a LEO subset (Section 1.2 & 3.2)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from evaluators.encounter_plane import b_plane_projection, pc_2d_fast, pc_3d_linear_montecarlo
from sim.covariance import propagate_covariance_numeric
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS


def run_3d_mc_validation(
    n_scenarios: int = 30,
    n_mc: int = 300_000,
    seed: int = SEED_BLOCKS["validate_3d_mc"][0],
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_scenarios):
        sc = generate_leo_conjunction(
            f"mc3d_{i:03d}", rng=rng, regime_id="R0", split="val", force_seed=seed + i
        )
        sp, cp, _ = propagate_covariance_numeric(sc.state_p_t0, sc.cov_p_t0, sc.t_tca_nom, sc.force_model_p)
        ss, cs, _ = propagate_covariance_numeric(sc.state_s_t0, sc.cov_s_t0, sc.t_tca_nom, sc.force_model_s)

        mu_2d, cov_2d, _ = b_plane_projection(sp[:3], sp[3:], ss[:3], ss[3:], cp[:3, :3], cs[:3, :3])
        pc_2d = pc_2d_fast(mu_2d, cov_2d, sc.hbr)
        pc_3d, se_3d = pc_3d_linear_montecarlo(
            sp[:3], sp[3:], ss[:3], ss[3:], cp, cs, sc.hbr, n_samples=n_mc, seed=seed + i
        )
        z_score = abs(pc_2d - pc_3d) / max(se_3d, 1e-12)
        rows.append({
            "scenario_id": sc.scenario_id,
            "v_rel_km_s": float(np.linalg.norm(sp[3:] - ss[3:]) / 1e3),
            "pc_2d": pc_2d,
            "pc_3d_mc": pc_3d,
            "se_3d": se_3d,
            "z_score": z_score,
            "within_3sigma": bool(z_score <= 3.0),
        })

    df = pd.DataFrame(rows)
    df.to_parquet(Path("results/validation_2d_vs_3d_mc.parquet"), index=False)
    print(
        f"2D vs 3D-MC Validation (n={n_scenarios}, {n_mc:,} draws/scenario): "
        f"within 3-sigma = {df['within_3sigma'].sum()}/{len(df)} ({100*df['within_3sigma'].mean():.1f}%) | "
        f"median |z| = {df['z_score'].median():.2f} | max |z| = {df['z_score'].max():.2f}",
        flush=True,
    )
    return df


if __name__ == "__main__":
    run_3d_mc_validation()
