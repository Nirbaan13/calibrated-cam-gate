"""Standalone ARM64 (Raspberry Pi 4/5 or GCP Tau T2A) runtime latency & deadline benchmark.

Loads calibrated (lam_A, lam_B, lam_F) strictly from a calibration JSON file (never hardcoded)
and executes the unified `gate.cascade.decide()` path.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import numpy as np
import pandas as pd

from gate.cascade import CascadeConfig, decide, default_fallback, default_refiner, load_calibrated_lambdas
from proposers.analytic import propose_analytic_tangential
from proposers.nn import SupervisedMLPProposer
from proposers.polynomial import solve_cam_recursive_poly
from proposers.rl import PPOProposer
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS


def _lam_or_inf(val) -> float:
    return float(np.inf) if val is None else float(val)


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
    lambdas_path: Path = Path("results/calibrated_lambdas_locked_spec.json"),
    n_scenarios: int = 200,
    deadlines_ms: tuple[float, ...] = (15.0, 25.0, 50.0, 100.0),
    model_dir: Path = Path("results/models"),
    out_dir: Path = Path("results"),
    tag: str | None = None,
) -> pd.DataFrame:
    import torch
    torch.set_num_threads(1)

    lam_data = load_calibrated_lambdas(lambdas_path)
    cfg_d = lam_data["config"]
    cfg = CascadeConfig(
        runtime_mode=cfg_d["runtime_mode"],
        iter_cap=int(cfg_d["iter_cap"]),
        cov_inflate=float(cfg_d.get("cov_inflate", 1.5)),
        dv_shrink=float(cfg_d.get("dv_shrink", 0.85)),
        refiner_target_log10_pc=float(cfg_d["refiner_target_log10_pc"]),
        fallback_target_log10_pc=float(cfg_d["fallback_target_log10_pc"]),
        escalate_target_log10_pc=float(cfg_d.get("escalate_target_log10_pc", -28.0)),
        fallback_search_mode=cfg_d["fallback_search_mode"],
        deadline_s=max(deadlines_ms) / 1e3,
    )

    p1 = SupervisedMLPProposer.load(model_dir / "p1_mlp.pt")
    p2 = PPOProposer.load(model_dir / "p2_ppo.pt")

    seed_start = SEED_BLOCKS["bench_arm64"][0]
    scenarios = [
        generate_leo_conjunction(
            f"arm_{i:04d}", rng=np.random.default_rng(seed_start + i), regime_id="R0", split="test", force_seed=seed_start + i
        )
        for i in range(n_scenarios)
    ]

    refiner_fn = lambda s, c, cap: default_refiner(s, c, cap, cfg)
    fallback_fn = lambda s: default_fallback(s, cfg)

    p1_lams = lam_data["proposers"]["P1_mlp"]
    _ = decide(
        scenarios[0],
        proposer=lambda s: p1.propose(s),
        refiner=refiner_fn,
        fallback_fn=fallback_fn,
        lam_A=_lam_or_inf(p1_lams["lam_A"]),
        lam_B=_lam_or_inf(p1_lams["lam_B"]),
        lam_F=_lam_or_inf(p1_lams["lam_F"]),
        config=cfg,
    )

    from dataclasses import replace as _dc_replace

    def _p3_fn(s):
        sc_inf = _dc_replace(s, cov_p_t0=s.cov_p_t0 * cfg.cov_inflate, cov_s_t0=s.cov_s_t0 * cfg.cov_inflate)
        dv = solve_cam_recursive_poly(sc_inf, dv_init=None, target_log10_pc=-16.0, iter_cap=cfg.iter_cap).dv / max(cfg.dv_shrink, 1e-6)
        n = float(np.linalg.norm(dv))
        return dv * (s.dv_max / n) if n > s.dv_max else dv

    def _p4_fn(s):
        sc_inf = _dc_replace(s, cov_p_t0=s.cov_p_t0 * cfg.cov_inflate, cov_s_t0=s.cov_s_t0 * cfg.cov_inflate)
        dv = propose_analytic_tangential(sc_inf, target_log10_pc=-16.0, mode=cfg.fallback_search_mode) / max(cfg.dv_shrink, 1e-6)
        n = float(np.linalg.norm(dv))
        return dv * (s.dv_max / n) if n > s.dv_max else dv

    proposer_fns = {
        "P1_mlp": lambda s: p1.propose(s),
        "P2_ppo": lambda s: p2.propose(s),
        "P3_poly": _p3_fn,
        "P4_analytic": _p4_fn,
    }

    arch = platform.machine()
    cpu_model = _cpu_model_string()
    cores = os.cpu_count() or 1
    file_tag = tag or arch

    rows = []
    sample_rows = []
    for pname, prop_fn in proposer_fns.items():
        pl = lam_data["proposers"][pname]
        lam_A, lam_B, lam_F = _lam_or_inf(pl["lam_A"]), _lam_or_inf(pl["lam_B"]), _lam_or_inf(pl["lam_F"])
        total_ms = []
        prop_ms = []
        gate_a_ms = []
        branches = []

        for sc in scenarios:
            dec = decide(
                scenario=sc,
                proposer=prop_fn,
                refiner=refiner_fn,
                fallback_fn=fallback_fn,
                lam_A=lam_A,
                lam_B=lam_B,
                lam_F=lam_F,
                config=cfg,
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
            "envelope": lam_data["envelope"],
            "cpu": cpu_model,
            "cores": cores,
            "proposer": pname,
            "lam_A": lam_A,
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

    print(f"\n=== Hardware Runtime Benchmark: {arch} ({cpu_model}, {cores} cores, {lam_data['envelope']}, n={n_scenarios}) ===", flush=True)
    cols = ["proposer", "lam_A", "mean_ms", "p95_ms", "p99_ms", "max_ms", "acc_A_rate"] + [f"miss_{int(d)}ms" for d in deadlines_ms]
    print(sum_df[cols].to_string(index=False), flush=True)
    print(f"Saved -> {sum_path}", flush=True)
    return sum_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARM64 / embedded runtime latency benchmark")
    parser.add_argument("--lambdas", type=Path, default=Path("results/calibrated_lambdas_locked_spec.json"))
    parser.add_argument("--n-scenarios", type=int, default=200)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()
    run_benchmark(lambdas_path=args.lambdas, n_scenarios=args.n_scenarios, tag=args.tag)
