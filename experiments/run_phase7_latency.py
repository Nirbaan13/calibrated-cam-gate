"""Phase 7: End-to-end runtime path latency & deadline-miss benchmark (proposer + G0-G2 + refiner + fallback).

Runs the full `gate.cascade.decide()` path across all 4 proposers (P1-P4) on held-out test scenarios,
measuring mean, p95, p99, max latency, and deadline-miss rate under onboard compute budgets
(e.g., 15 ms, 25 ms, 50 ms). Portable directly to ARM64 (Raspberry Pi / GCP Tau T2A).
"""

from __future__ import annotations

from pathlib import Path
import platform
import numpy as np
import pandas as pd

from gate.cascade import decide
from proposers.analytic import propose_analytic_tangential
from proposers.nn import SupervisedMLPProposer
from proposers.polynomial import refine_candidate, solve_cam_recursive_poly
from proposers.rl import PPOProposer
from sim.scenarios import generate_leo_conjunction


def run_latency_benchmark(
    n_scenarios: int = 150,
    deadlines_ms: tuple[float, ...] = (15.0, 25.0, 50.0),
    model_dir: Path = Path("results/models"),
) -> pd.DataFrame:
    p1 = SupervisedMLPProposer.load(model_dir / "p1_mlp.pt")
    p2 = PPOProposer.load(model_dir / "p2_ppo.pt")

    rng = np.random.default_rng(777)
    scenarios = [generate_leo_conjunction(f"lat_{i:04d}", rng=rng, regime_id="R0", split="test") for i in range(n_scenarios)]

    # Warm up Numba JIT & PyTorch inference
    _ = decide(
        scenarios[0],
        proposer=lambda s: p1.propose(s),
        refiner=lambda s, c, cap: refine_candidate(s, c, iter_cap=cap, target_log10_pc=-6.5),
        lam_A=2.3,
        lam_B=2.5,
        lam_F=4.0,
        iter_cap=6,
        deadline_s=0.05,
        runtime_mode="j2_stm",
    )

    configs = [
        ("P1_mlp", lambda s: p1.propose(s), 2.30, 2.51, 4.03),
        ("P2_ppo", lambda s: p2.propose(s), 0.61, 2.51, 0.00),
        ("P3_poly", lambda s: solve_cam_recursive_poly(s, dv_init=None, target_log10_pc=-5.5, iter_cap=6).dv, 1.53, 2.51, 4.03),
        ("P4_analytic", lambda s: propose_analytic_tangential(s, target_log10_pc=-5.5, mode="j2_drag_cw"), 2.39, 2.51, 4.03),
    ]

    refiner_fn = lambda s, c, cap: refine_candidate(s, c, iter_cap=cap, target_log10_pc=-6.5)

    rows = []
    detail_rows = []
    arch = f"{platform.machine()} / {platform.processor() or 'cpu'}"
    for pname, prop_fn, lam_A, lam_B, lam_F in configs:
        lats_ms = []
        branches = []
        for sc in scenarios:
            dec = decide(
                scenario=sc,
                proposer=prop_fn,
                refiner=refiner_fn,
                lam_A=lam_A,
                lam_B=lam_B,
                lam_F=lam_F,
                iter_cap=6,
                deadline_s=0.050,
                runtime_mode="j2_stm",
            )
            ms = dec.total_latency_s * 1e3
            lats_ms.append(ms)
            branches.append(dec.branch)
            detail_rows.append({"proposer": pname, "latency_ms": ms, "branch": dec.branch})

        arr = np.array(lats_ms)
        row = {
            "arch": arch,
            "proposer": pname,
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(np.max(arr)),
            "acc_A_rate": float(np.mean([b == "accepted_A" for b in branches])),
        }
        for d in deadlines_ms:
            row[f"miss_{int(d)}ms"] = float(np.mean(arr > d))
        rows.append(row)

    sum_df = pd.DataFrame(rows)
    det_df = pd.DataFrame(detail_rows)
    sum_df.to_parquet(Path("results/phase7_latency_summary.parquet"), index=False)
    det_df.to_parquet(Path("results/phase7_latency_samples.parquet"), index=False)
    print(f"\n=== Phase 7 Runtime Path Latency ({arch}, n={n_scenarios}) ===", flush=True)
    print(sum_df.to_string(index=False), flush=True)
    return sum_df


if __name__ == "__main__":
    run_latency_benchmark()
