"""End-to-end runtime path latency & deadline-miss benchmark loading calibrated lambdas from file."""

from __future__ import annotations

import argparse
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


def run_latency_benchmark(
    lambdas_path: Path = Path("results/calibrated_lambdas_locked_spec.json"),
    n_scenarios: int = 150,
    deadlines_ms: tuple[float, ...] = (15.0, 25.0, 50.0),
    model_dir: Path = Path("results/models"),
) -> pd.DataFrame:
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

    seed_start = SEED_BLOCKS["phase7_latency_x86"][0]
    scenarios = [
        generate_leo_conjunction(
            f"lat_{i:04d}", rng=np.random.default_rng(seed_start + i), regime_id="R0", split="test", force_seed=seed_start + i
        )
        for i in range(n_scenarios)
    ]

    refiner_fn = lambda s, c, cap: default_refiner(s, c, cap, cfg)
    fallback_fn = lambda s: default_fallback(s, cfg)

    # Warm up Numba JIT & PyTorch inference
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

    rows = []
    detail_rows = []
    arch = f"{platform.machine()} / {platform.processor() or 'cpu'}"
    for pname, prop_fn in proposer_fns.items():
        pl = lam_data["proposers"][pname]
        lam_A, lam_B, lam_F = _lam_or_inf(pl["lam_A"]), _lam_or_inf(pl["lam_B"]), _lam_or_inf(pl["lam_F"])
        lats_ms = []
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
            ms = dec.total_latency_s * 1e3
            lats_ms.append(ms)
            branches.append(dec.branch)
            detail_rows.append({"proposer": pname, "latency_ms": ms, "branch": dec.branch})

        arr = np.array(lats_ms)
        row = {
            "arch": arch,
            "envelope": lam_data["envelope"],
            "proposer": pname,
            "lam_A": lam_A,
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
    env_tag = lam_data["envelope"]
    sum_df.to_parquet(Path(f"results/phase7_latency_summary_{env_tag}.parquet"), index=False)
    det_df.to_parquet(Path(f"results/phase7_latency_samples_{env_tag}.parquet"), index=False)
    print(f"\n=== Runtime Path Latency ({arch}, {env_tag}, n={n_scenarios}) ===", flush=True)
    print(sum_df.to_string(index=False), flush=True)
    return sum_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latency benchmark using calibrated lambdas file")
    parser.add_argument("--lambdas", type=Path, default=Path("results/calibrated_lambdas_locked_spec.json"))
    parser.add_argument("--n-scenarios", type=int, default=150)
    args = parser.parse_args()
    run_latency_benchmark(lambdas_path=args.lambdas, n_scenarios=args.n_scenarios)
