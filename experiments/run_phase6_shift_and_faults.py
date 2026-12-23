"""Phase 6: Perturbation Regime Shift Matrix (R0-R6) & Out-of-Envelope Fault Sweeps (H2).

Evaluates:
  - Part A (Regime Matrix R0-R6): Naive (lam=0), Unadjusted R0-CRC, Mondrian (regime-specific) CRC,
    and Covariate-Shift Weighted CRC across alpha in {0.005, 0.01, 0.02, 0.05}.
    Regime R6 (held-out diurnal-bulge atmosphere) NEVER enters calibration and is reported strictly
    as empirical robustness.
  - Part B (Fault Sweeps): In-envelope vs out-of-envelope stress tests for thrust scale,
    pointing error, covariance mis-scaling, and missed-burn probability.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from evaluators.reference_pc import evaluate_reference_pc
from gate.calibrate_crc import crc_lambda, default_lambda_grid, evaluate_gate, weighted_crc_lambda
from gate.cascade import check_stage
from proposers.base import extract_scenario_features
from proposers.rl import PPOProposer
from sim.faults import FaultDraw, FaultEnvelope, locked_fault_envelope, narrow_sensitivity_envelope, sample_fault
from sim.scenarios import generate_leo_conjunction
from sim.seeds import SEED_BLOCKS


def _eval_regime_worker(args):
    idx, regime_id, split, seed, envelope, model_path = args
    rng = np.random.default_rng(seed)
    sc = generate_leo_conjunction(
        f"{regime_id}_{idx:05d}", rng=rng, regime_id=regime_id, split=split, force_seed=seed
    )
    feats = extract_scenario_features(sc)

    global _WORKER_P2
    if "_WORKER_P2" not in globals() or _WORKER_P2 is None:
        _WORKER_P2 = PPOProposer.load(Path(model_path))

    dv = _WORKER_P2.propose(sc, feats=feats)
    _, phat = check_stage(sc, dv, mode="j2_stm")

    fault = sample_fault(envelope, np.random.default_rng(700000 + seed))
    ref = evaluate_reference_pc(sc, dv, fault=fault)
    return (
        phat,
        ref.log10_pc,
        ref.unsafe,
        float(np.linalg.norm(dv)),
        feats.x,
    )


def _estimate_density_ratios(X_cal: np.ndarray, X_test: np.ndarray, max_weight: float = 10.0) -> np.ndarray:
    """Estimate covariate-shift importance weights w(x) = p_test(x)/p_cal(x) via L2 logistic regression."""
    X_all = np.vstack([X_cal, X_test]).astype(np.float64)
    mu = X_all.mean(axis=0)
    sd = np.maximum(X_all.std(axis=0), 1e-4)
    Z_cal = (X_cal - mu) / sd
    Z_te = (X_test - mu) / sd

    Z = np.hstack([np.vstack([Z_cal, Z_te]), np.ones((len(X_all), 1))])
    y = np.concatenate([np.zeros(len(X_cal)), np.ones(len(X_test))])
    reg = 1.0

    def loss_and_grad(w):
        logits = np.clip(Z @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        loss = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)) + 0.5 * reg * np.sum(w[:-1] ** 2) / len(y)
        grad = (Z.T @ (p - y)) / len(y)
        grad[:-1] += (reg / len(y)) * w[:-1]
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
    w_opt = res.x
    logits_cal = np.clip(np.hstack([Z_cal, np.ones((len(Z_cal), 1))]) @ w_opt, -15.0, 15.0)
    ratios = np.exp(logits_cal) * (len(X_cal) / max(len(X_test), 1))
    return np.clip(ratios, 0.1, max_weight)


def run_regime_matrix(
    regimes: tuple[str, ...] = ("R0", "R1", "R2", "R3", "R4", "R5", "R6"),
    n_cal: int = 500,
    n_test: int = 500,
    alphas: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
    model_path: Path = Path("results/models/p2_ppo.pt"),
    envelope: FaultEnvelope | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    if envelope is None:
        envelope = locked_fault_envelope()
    if cache_dir is None:
        cache_dir = Path("results") / f"cache_phase6_{envelope.name}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(os.cpu_count() or 1, 4))

    data: dict[str, dict[str, np.ndarray]] = {}
    regime_seed_start = SEED_BLOCKS["phase6_regimes"][0]
    for r_idx, reg in enumerate(regimes):
        cfile = cache_dir / f"regime_{reg}.npz"
        if cfile.exists():
            z = np.load(cfile)
            data[reg] = {k: z[k] for k in z.files}
            print(f"[{reg}] Loaded cached {len(z['phat'])} scenarios ({envelope.name})", flush=True)
            continue

        t0 = time.perf_counter()
        base_seed = regime_seed_start + r_idx * 10000
        tasks = [
            (
                i,
                reg,
                "cal" if i < n_cal else "test",
                base_seed + i,
                envelope,
                str(model_path),
            )
            for i in range(n_cal + n_test)
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res = list(ex.map(_eval_regime_worker, tasks, chunksize=32))

        phat = np.array([r[0] for r in res], dtype=np.float64)
        pstar = np.array([r[1] for r in res], dtype=np.float64)
        u = np.array([r[2] for r in res], dtype=np.int64)
        dv = np.array([r[3] for r in res], dtype=np.float64)
        X = np.stack([r[4] for r in res])
        np.savez_compressed(cfile, phat=phat, pstar=pstar, u=u, dv=dv, X=X)
        data[reg] = {"phat": phat, "pstar": pstar, "u": u, "dv": dv, "X": X}
        print(
            f"[{reg}] Generated & cached {len(phat)} scenarios in {time.perf_counter()-t0:.1f}s | "
            f"res_p95={np.percentile(pstar - phat, 95):+.2f} | naive_risk={evaluate_gate(phat[n_cal:], u[n_cal:], 0.0)['joint_risk']:.4f}",
            flush=True,
        )

    lams = default_lambda_grid(10.0, 1001)
    log_plim = -4.0

    # R0 calibration pool
    phat_r0_cal = data["R0"]["phat"][:n_cal]
    u_r0_cal = data["R0"]["u"][:n_cal]
    X_r0_cal = data["R0"]["X"][:n_cal]

    rows = []
    for reg in regimes:
        phat_cal = data[reg]["phat"][:n_cal]
        u_cal = data[reg]["u"][:n_cal]
        phat_te = data[reg]["phat"][n_cal:]
        u_te = data[reg]["u"][n_cal:]
        X_te = data[reg]["X"][n_cal:]

        # Covariate-shift weights from R0_cal -> reg_test
        weights = _estimate_density_ratios(X_r0_cal, X_te)

        for alpha in alphas:
            lam_r0 = crc_lambda(phat_r0_cal, u_r0_cal, alpha=alpha, lams=lams, log_plim=log_plim)
            lam_w = weighted_crc_lambda(phat_r0_cal, u_r0_cal, weights=weights, alpha=alpha, lams=lams, log_plim=log_plim)
            # R6 is strictly held-out (never enters Mondrian calibration!)
            lam_mon = (
                crc_lambda(phat_cal, u_cal, alpha=alpha, lams=lams, log_plim=log_plim)
                if reg != "R6"
                else float(np.nan)
            )

            for method, lam in [
                ("Naive (lam=0)", 0.0),
                ("Unadjusted R0-CRC", lam_r0),
                ("Weighted R0-CRC", lam_w),
                ("Mondrian CRC", lam_mon),
            ]:
                if np.isnan(lam):
                    continue
                m = evaluate_gate(phat_te, u_te, lam, log_plim=log_plim)
                rows.append({
                    "regime": reg,
                    "guaranteed": (method == "Mondrian CRC" and reg != "R6") or (method == "Unadjusted R0-CRC" and reg == "R0"),
                    "alpha": alpha,
                    "method": method,
                    "lam": float(lam),
                    "joint_risk": m["joint_risk"],
                    "cond_risk": m["conditional_risk"],
                    "accept_rate": m["accept_rate"],
                    "safe_acc": m["safe_accept_rate"],
                })

    res_df = pd.DataFrame(rows)
    res_df.to_parquet(Path("results/phase6_regime_matrix.parquet"), index=False)
    print("\n=== Phase 6 Regime Shift Matrix (alpha = 0.01, n_test = 500) ===", flush=True)
    sub = res_df[res_df["alpha"] == 0.01]
    print(sub.to_string(index=False), flush=True)
    return res_df


def _fault_sweep_worker(args):
    idx, seed, fault_type, fault_val, model_path = args
    rng = np.random.default_rng(seed)
    sc = generate_leo_conjunction(
        f"fs_{idx:05d}", rng=rng, regime_id="R0", split="test", force_seed=seed
    )
    feats = extract_scenario_features(sc)

    global _WORKER_P2
    if "_WORKER_P2" not in globals() or _WORKER_P2 is None:
        _WORKER_P2 = PPOProposer.load(Path(model_path))

    dv = _WORKER_P2.propose(sc, feats=feats)
    _, phat = check_stage(sc, dv, mode="j2_stm")

    frng = np.random.default_rng(800000 + seed)
    axis = frng.standard_normal(3)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)

    if fault_type == "thrust_scale":
        fault = FaultDraw(False, float(fault_val), np.deg2rad(2.0), axis, 15.0, 1.0)
    elif fault_type == "pointing_deg":
        fault = FaultDraw(False, 1.0, float(np.deg2rad(fault_val)), axis, 15.0, 1.0)
    elif fault_type == "cov_scale":
        fault = FaultDraw(False, 1.0, np.deg2rad(2.0), axis, 15.0, float(fault_val))
    elif fault_type == "missed_prob":
        missed = bool(frng.random() < float(fault_val))
        fault = FaultDraw(missed, 1.0, np.deg2rad(2.0), axis, 15.0, 1.0)
    else:
        raise ValueError(fault_type)

    ref = evaluate_reference_pc(sc, dv, fault=fault)
    return phat, ref.log10_pc, ref.unsafe


def run_fault_sweeps(
    n_test: int = 300,
    model_path: Path = Path("results/models/p2_ppo.pt"),
    envelope: FaultEnvelope | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Run in-envelope and out-of-envelope fault stress sweeps using R0-calibrated lambda."""
    if envelope is None:
        envelope = locked_fault_envelope()
    if cache_dir is None:
        cache_dir = Path("results") / f"cache_phase6_{envelope.name}"
    r0_npz = np.load(cache_dir / "regime_R0.npz")
    n_cal = len(r0_npz["phat"]) // 2
    lams = default_lambda_grid(12.0, 1201)
    lam_r0_01 = crc_lambda(r0_npz["phat"][:n_cal], r0_npz["u"][:n_cal], alpha=0.01, lams=lams)

    sweeps = [
        ("thrust_scale", [0.3, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5], (envelope.scale_min, envelope.scale_max)),
        ("pointing_deg", [0.0, 2.0, 5.0, 10.0, 15.0, 25.0], (0.0, envelope.pointing_deg_max)),
        ("cov_scale", [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], (envelope.cov_scale_min, envelope.cov_scale_max)),
        ("missed_prob", [0.0, 0.005, 0.01, 0.02, 0.05, 0.10], (0.0, envelope.missed_burn_prob)),
    ]

    sweep_seed_start = SEED_BLOCKS["phase6_fault_sweeps"][0]
    n_workers = max(1, min(os.cpu_count() or 1, 4))
    rows = []
    for ftype, vals, (lo, hi) in sweeps:
        t0 = time.perf_counter()
        for val in vals:
            tasks = [(i, sweep_seed_start + i, ftype, val, str(model_path)) for i in range(n_test)]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                res = list(ex.map(_fault_sweep_worker, tasks, chunksize=32))
            phat = np.array([r[0] for r in res])
            u = np.array([r[2] for r in res], dtype=np.int64)
            m_crc = evaluate_gate(phat, u, lam_r0_01)
            m_naive = evaluate_gate(phat, u, 0.0)
            rows.append({
                "envelope": envelope.name,
                "fault_type": ftype,
                "fault_value": float(val),
                "in_envelope": bool(lo <= val <= hi),
                "lam_r0": float(lam_r0_01),
                "crc_joint_risk": m_crc["joint_risk"],
                "crc_accept_rate": m_crc["accept_rate"],
                "naive_joint_risk": m_naive["joint_risk"],
            })
        print(f"Completed fault sweep '{ftype}' ({len(vals)} points) in {time.perf_counter()-t0:.1f}s", flush=True)

    df_f = pd.DataFrame(rows)
    df_f.to_parquet(Path(f"results/phase6_fault_sweeps_{envelope.name}.parquet"), index=False)
    print(f"\n=== Fault Sweeps ({envelope.name}, R0-CRC lam={lam_r0_01:.2f}, n_test={n_test}) ===", flush=True)
    print(df_f.to_string(index=False), flush=True)
    return df_f


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Regime shift matrix and fault stress sweeps")
    parser.add_argument("mode", nargs="?", choices=["all", "regimes", "faults"], default="all")
    parser.add_argument("--envelope", choices=["locked_spec", "narrow_sensitivity"], default="locked_spec")
    args = parser.parse_args()
    env = locked_fault_envelope() if args.envelope == "locked_spec" else narrow_sensitivity_envelope()
    if args.mode in ("all", "regimes"):
        run_regime_matrix(envelope=env)
    if args.mode in ("all", "faults"):
        run_fault_sweeps(envelope=env)
