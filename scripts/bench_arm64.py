"""Standalone ARM64 (Raspberry Pi 4/5 or GCP Tau T2A) runtime latency & deadline benchmark.

Benchmarks the complete onboard runtime path:
    Proposer -> G0 -> G1 (independent j2_stm) -> G2 -> Refiner (iter_cap=6) -> Fallback
Logs per-stage mean/p95/p99/max latency, deadline-miss rates at 15/25/50/100 ms, and
hardware telemetry to Parquet + Markdown table.
"""

from __future__ import annotations

import argparse
import os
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


def _cpu_model_string() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith(("model name", "model\t", "hardware")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def run_benchmark(
    n_scenarios: int = 200,
    deadlines_ms: tuple[float, ...] = (15.0, 25.0, 50.0, 100.0),
    model_dir: Path = Path("results/models"),
    out_dir: Path = Path("results"),
    tag: str | None = None,
) -> pd.DataFrame:
    # Single-thread PyTorch to reflect deterministic embedded onboard execution
    import torch
    torch.set_num_threads(1)

    p1 = SupervisedMLPProposer.load(model_dir / "p1_mlp.pt")
    p2 = PPOProposer.load(model_dir / "p2_ppo.pt")

    rng = np.random.default_rng(202607)
    scenarios = [
        generate_leo_conjunction(f"arm_{i:04d}", rng=rng, regime_id="R0", split="test")
        for i in range(n_scenarios)
    ]

    refiner_fn = lambda s, c, cap: refine_candidate(s, c, iter_cap=cap, target_log10_pc=-6.5)

    # Warm up Numba JIT + PyTorch
    _ = decide(
        scenarios[0],
        proposer=lambda s: p1.propose(s),
        refiner=refiner_fn,
        lam_A=1.20,
        lam_B=2.51,
        lam_F=4.03,
        iter_cap=6,
        deadline_s=0.10,
        runtime_mode="j2_stm",
    )

    configs = [
        ("P1_mlp", lambda s: p1.propose(s), 1.20, 2.51, 4.03),
        ("P2_ppo", lambda s: p2.propose(s), 0.61, 2.51, 0.00),
        ("P3_poly", lambda s: solve_cam_recursive_poly(s, dv_init=None, target_log10_pc=-5.5, iter_cap=6).dv, 1.53, 2.51, 4.03),
        ("P4_analytic", lambda s: propose_analytic_tangential(s, target_log10_pc=-5.5, mode="j2_drag_cw"), 2.39, 2.51, 4.03),
    ]

    arch = platform.machine()
    cpu_model = _cpu_model_string()
    cores = os.cpu_count() or 1
    file_tag = tag or arch

    rows = []
    sample_rows = []
    for pname, prop_fn, lam_A, lam_B, lam_F in configs:
        total_ms = []
        prop_ms = []
        gate_a_ms = []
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
                deadline_s=max(deadlines_ms) / 1e3,
                runtime_mode="j2_stm",
            )
            t_ms = dec.total_latency_s * 1e3
            total_ms.append(t_ms)
            prop_ms.append(dec.stage_latencies_s.get("proposer", 0.0) * 1e3)
            gate_a_ms.append(dec.stage_latencies_s.get("gate_A", 0.0) * 1e3)
            branches.append(dec.branch)
            sample_rows.append({"arch": arch, "proposer": pname, "latency_ms": t_ms, "branch": dec.branch})

        arr = np.array(total_ms)
        row = {
            "arch": arch,
            "cpu": cpu_model,
            "cores": cores,
            "proposer": pname,
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(np.max(arr)),
            "prop_mean_ms": float(np.mean(prop_ms)),
            "gateA_mean_ms": float(np.mean(gate_a_ms)),
            "acc_A_rate": float(np.mean([b == "accepted_A" for b in branches])),
        }
        for d in deadlines_ms:
            row[f"miss_{int(d)}ms"] = float(np.mean(arr > d))
        rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    sum_df = pd.DataFrame(rows)
    det_df = pd.DataFrame(sample_rows)
    sum_path = out_dir / f"latency_summary_{file_tag}.parquet"
    det_path = out_dir / f"latency_samples_{file_tag}.parquet"
    sum_df.to_parquet(sum_path, index=False)
    det_df.to_parquet(det_path, index=False)

    print(f"\n=== Hardware Runtime Benchmark: {arch} ({cpu_model}, {cores} cores, n={n_scenarios}) ===", flush=True)
    cols = ["proposer", "mean_ms", "p95_ms", "p99_ms", "max_ms", "acc_A_rate"] + [f"miss_{int(d)}ms" for d in deadlines_ms]
    print(sum_df[cols].to_string(index=False), flush=True)
    print(f"Saved -> {sum_path}", flush=True)
    return sum_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARM64 / embedded runtime latency benchmark")
    parser.add_argument("--n-scenarios", type=int, default=200)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()
    run_benchmark(n_scenarios=args.n_scenarios, tag=args.tag)
