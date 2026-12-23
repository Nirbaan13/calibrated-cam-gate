"""High-throughput multi-core scale-up runner for GCP (e.g., c3-standard-44 / c3-standard-88).

Generates n_cal (default 3,000) + n_test (default 20,000) scenarios per regime across R0-R6
with preemption-safe shard checkpointing, then evaluates CRC, Mondrian CRC, Weighted CRC,
LTT exact binomial (at alpha = 0.01 and alpha = 1e-3), DRO-CVaR, and Naive gates with
exact binomial 95% confidence intervals.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy import stats

from evaluators.reference_pc import evaluate_reference_pc
from experiments.run_phase6_shift_and_faults import _estimate_density_ratios
from gate.calibrate_crc import crc_lambda, default_lambda_grid, evaluate_gate, weighted_crc_lambda
from gate.calibrate_cvar import cvar_margin_lambda
from gate.calibrate_ltt import ltt_binomial_lambda
from gate.cascade import check_stage
from proposers.base import extract_scenario_features
from proposers.nn import SupervisedMLPProposer
from proposers.rl import PPOProposer
from sim.faults import FaultEnvelope, locked_fault_envelope, narrow_sensitivity_envelope, sample_fault
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS

_WORKER_MODEL = None
_WORKER_PROPOSER_NAME = None


def _eval_worker(args):
    idx, regime_id, split, seed, envelope, proposer_name, model_path = args
    global _WORKER_MODEL, _WORKER_PROPOSER_NAME
    if _WORKER_MODEL is None or _WORKER_PROPOSER_NAME != proposer_name:
        if proposer_name == "P1_mlp":
            _WORKER_MODEL = SupervisedMLPProposer.load(Path(model_path))
        elif proposer_name == "P2_ppo":
            _WORKER_MODEL = PPOProposer.load(Path(model_path))
        else:
            raise ValueError(f"Unsupported proposer: {proposer_name}")
        _WORKER_PROPOSER_NAME = proposer_name

    rng = np.random.default_rng(seed)
    sc = generate_leo_conjunction(
        f"{regime_id}_{idx:07d}", rng=rng, regime_id=regime_id, split=split, force_seed=seed
    )
    feats = extract_scenario_features(sc)
    dv = _WORKER_MODEL.propose(sc, feats=feats)
    _, phat = check_stage(sc, dv, mode="j2_stm")

    fault = sample_fault(envelope, np.random.default_rng(1_700_000 + seed))
    ref = evaluate_reference_pc(sc, dv, fault=fault)
    return phat, ref.log10_pc, ref.unsafe, float(np.linalg.norm(dv)), feats.x


def _clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    return float(stats.beta.ppf(conf, k + 1, n - k))


def _run_regime_sharded(
    regime_id: str,
    n_cal: int,
    n_test: int,
    shard_size: int,
    workers: int,
    proposer_name: str,
    model_path: Path,
    envelope: FaultEnvelope,
    out_dir: Path,
    base_seed: int,
) -> dict[str, np.ndarray]:
    n_total = n_cal + n_test
    n_shards = int(np.ceil(n_total / shard_size))
    phat_parts, pstar_parts, u_parts, dv_parts, x_parts = [], [], [], [], []

    for s_idx in range(n_shards):
        start = s_idx * shard_size
        end = min(n_total, start + shard_size)
        shard_path = out_dir / f"{proposer_name}_{regime_id}_shard{s_idx:03d}_{start}_{end}.npz"
        if shard_path.exists():
            z = np.load(shard_path)
            phat_parts.append(z["phat"])
            pstar_parts.append(z["pstar"])
            u_parts.append(z["u"])
            dv_parts.append(z["dv"])
            x_parts.append(z["X"])
            continue

        t0 = time.perf_counter()
        tasks = [
            (
                i,
                regime_id,
                "cal" if i < n_cal else "test",
                base_seed + i,
                envelope,
                proposer_name,
                str(model_path),
            )
            for i in range(start, end)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_eval_worker, tasks, chunksize=32))

        phat = np.array([r[0] for r in res], dtype=np.float64)
        pstar = np.array([r[1] for r in res], dtype=np.float64)
        u = np.array([r[2] for r in res], dtype=np.int64)
        dv = np.array([r[3] for r in res], dtype=np.float64)
        X = np.stack([r[4] for r in res])
        np.savez_compressed(shard_path, phat=phat, pstar=pstar, u=u, dv=dv, X=X)

        phat_parts.append(phat)
        pstar_parts.append(pstar)
        u_parts.append(u)
        dv_parts.append(dv)
        x_parts.append(X)
        print(
            f"[{regime_id}] shard {s_idx+1}/{n_shards} ({end - start} scenarios) in {time.perf_counter()-t0:.1f}s "
            f"on {workers} cores",
            flush=True,
        )

    return {
        "phat": np.concatenate(phat_parts),
        "pstar": np.concatenate(pstar_parts),
        "u": np.concatenate(u_parts),
        "dv": np.concatenate(dv_parts),
        "X": np.vstack(x_parts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="High-throughput GCP scale-up runner")
    parser.add_argument("--proposer", choices=["P1_mlp", "P2_ppo"], default="P1_mlp")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--regimes", nargs="+", default=["R0", "R1", "R2", "R3", "R4", "R5", "R6"])
    parser.add_argument("--n-cal", type=int, default=3000)
    parser.add_argument("--n-test", type=int, default=20000)
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument(
        "--envelope",
        choices=["locked_spec", "narrow_sensitivity"],
        default="locked_spec",
        help="Fault envelope: locked_spec (default) or labelled narrow_sensitivity case.",
    )
    parser.add_argument(
        "--missed-burn-prob",
        type=float,
        default=0.001,
        help="Missed-burn probability (used only with --envelope narrow_sensitivity).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/scaleup"))
    args = parser.parse_args()

    model_path = args.model_path or Path(
        "results/models/p1_mlp.pt" if args.proposer == "P1_mlp" else "results/models/p2_ppo.pt"
    )
    envelope = (
        locked_fault_envelope()
        if args.envelope == "locked_spec"
        else narrow_sensitivity_envelope(missed_burn_prob=args.missed_burn_prob)
    )
    env_out_dir = args.out_dir / envelope.name
    env_out_dir.mkdir(parents=True, exist_ok=True)

    scaleup_seed_base = SEED_BLOCKS["scaleup"][0]
    data: dict[str, dict[str, np.ndarray]] = {}
    for r_idx, reg in enumerate(args.regimes):
        data[reg] = _run_regime_sharded(
            regime_id=reg,
            n_cal=args.n_cal,
            n_test=args.n_test,
            shard_size=args.shard_size,
            workers=args.workers,
            proposer_name=args.proposer,
            model_path=model_path,
            envelope=envelope,
            out_dir=env_out_dir,
            base_seed=scaleup_seed_base + r_idx * 1_000_000,
        )

    lams = default_lambda_grid(12.0, 1201)
    ltt_grid = np.linspace(0.0, 12.0, 41)  # K = 41 grid points
    alphas = (1e-3, 5e-3, 1e-2, 2e-2, 5e-2)
    n_cal = args.n_cal

    phat_r0 = data["R0"]["phat"][:n_cal]
    u_r0 = data["R0"]["u"][:n_cal]
    X_r0 = data["R0"]["X"][:n_cal]

    rows = []
    for reg in args.regimes:
        phat_cal = data[reg]["phat"][:n_cal]
        pstar_cal = data[reg]["pstar"][:n_cal]
        u_cal = data[reg]["u"][:n_cal]
        phat_te = data[reg]["phat"][n_cal:]
        u_te = data[reg]["u"][n_cal:]
        X_te = data[reg]["X"][n_cal:]

        weights = _estimate_density_ratios(X_r0, X_te[: min(len(X_te), 5000)])

        for alpha in alphas:
            lam_r0 = crc_lambda(phat_r0, u_r0, alpha=alpha, lams=lams)
            lam_w = weighted_crc_lambda(phat_r0, u_r0, weights=weights, alpha=alpha, lams=lams)
            lam_mon = crc_lambda(phat_cal, u_cal, alpha=alpha, lams=lams) if reg != "R6" else float(np.nan)
            lam_ltt = (
                ltt_binomial_lambda(phat_cal, u_cal, alpha=alpha, delta=0.05, grid=ltt_grid)
                if reg != "R6"
                else None
            )
            lam_cvar = cvar_margin_lambda(phat_cal, pstar_cal, alpha=alpha) if reg != "R6" else float(np.nan)

            candidates = [
                ("Naive (lam=0)", 0.0),
                ("Unadjusted R0-CRC", lam_r0),
                ("Weighted R0-CRC", lam_w),
                ("Mondrian CRC", lam_mon),
                ("LTT (d=0.05,K=41)", float(np.inf) if lam_ltt is None else float(lam_ltt)),
                ("DRO-CVaR", lam_cvar),
            ]
            for method, lam in candidates:
                if np.isnan(lam):
                    continue
                if reg == "R6" and method in ("Mondrian CRC", "LTT (d=0.05,K=41)", "DRO-CVaR"):
                    continue
                m = evaluate_gate(phat_te, u_te, lam)
                k = int(m["accepted_unsafe"])
                n_te = int(m["n"])
                m_acc = int(m["accepted"])
                rows.append({
                    "envelope": envelope.name,
                    "proposer": args.proposer,
                    "regime": reg,
                    "alpha": alpha,
                    "method": method,
                    "lam": float(lam),
                    "joint_risk": m["joint_risk"],
                    "joint_95_upper": _clopper_pearson_upper(k, n_te, 0.95),
                    "cond_risk": m["conditional_risk"],
                    "cond_95_upper": _clopper_pearson_upper(k, m_acc, 0.95) if m_acc > 0 else 1.0,
                    "accept_rate": m["accept_rate"],
                    "safe_acc": m["safe_accept_rate"],
                    "n_cal": n_cal,
                    "n_test": n_te,
                })

    res_df = pd.DataFrame(rows)
    out_pq = env_out_dir / f"scaleup_{args.proposer}_{envelope.name}_cal{n_cal}_test{args.n_test}.parquet"
    res_df.to_parquet(out_pq, index=False)
    print(f"\nSaved full scale-up summary -> {out_pq}", flush=True)
    for a in (0.01, 0.001):
        print(
            f"\n=== Scale-Up Summary (envelope={envelope.name}, alpha={a}, n_cal={n_cal}, n_test={args.n_test}) ===",
            flush=True,
        )
        print(res_df[res_df["alpha"] == a].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
