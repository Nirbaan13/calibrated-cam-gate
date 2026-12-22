"""Phase 8: Generate publication-ready figures directly from cached Parquet & NPZ results."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

OUT_DIR = Path("results/figures")


def make_fig1_residuals_and_risk_vs_alpha() -> Path:
    cache_dir = Path("results/cache_phase6")
    df_reg = pd.read_parquet("results/phase6_regime_matrix.parquet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Residual CDF/hist across R0, R1, R5, R6
    for reg, color, label in [
        ("R0", "#1f77b4", "R0 (nominal)"),
        ("R1", "#ff7f0e", "R1 (high solar drag)"),
        ("R5", "#d62728", "R5 (combined shift)"),
        ("R6", "#9467bd", "R6 (held-out diurnal)"),
    ]:
        z = np.load(cache_dir / f"regime_{reg}.npz")
        res = np.clip(z["pstar"] - z["phat"], -3.0, 12.0)
        xs = np.sort(res)
        ys = np.linspace(0, 1, len(xs))
        ax1.plot(xs, ys, label=label, color=color, lw=1.8)
    ax1.axvline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax1.set_xlabel(r"Evaluator residual $e = \log_{10} P_c^* - \hat{p}$ (decades)")
    ax1.set_ylabel("Empirical CDF")
    ax1.set_title("A. Runtime vs Reference Evaluator Residuals")
    ax1.legend(loc="lower right")

    # Right: Observed risk vs target alpha on R0 and R5
    r0 = df_reg[df_reg["regime"] == "R0"]
    r5 = df_reg[df_reg["regime"] == "R5"]
    alphas = sorted(r0["alpha"].unique())

    ax2.plot([0, max(alphas) * 1.05], [0, max(alphas) * 1.05], "k--", lw=1.2, label=r"Guarantee line ($R = \alpha$)")
    for sub, method, color, marker, label in [
        (r0, "Naive (lam=0)", "#7f7f7f", "s", "R0 Naive ($\\lambda=0$)"),
        (r0, "Mondrian CRC", "#1f77b4", "o", "R0 CRC (in-distribution)"),
        (r5, "Unadjusted R0-CRC", "#d62728", "^", "R5 Unadjusted R0-CRC (shift)"),
        (r5, "Mondrian CRC", "#2ca02c", "D", "R5 Mondrian CRC (restored)"),
    ]:
        s = sub[sub["method"] == method].sort_values("alpha")
        ax2.plot(s["alpha"], s["joint_risk"], marker=marker, color=color, lw=1.8, label=label)

    ax2.set_xlabel(r"Target joint risk $\alpha$")
    ax2.set_ylabel("Observed test joint risk")
    ax2.set_title("B. Observed Joint Risk vs Target $\\alpha$")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    out = OUT_DIR / "fig1_residuals_and_risk_vs_alpha.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_regime_shift_matrix() -> Path:
    df_reg = pd.read_parquet("results/phase6_regime_matrix.parquet")
    sub = df_reg[df_reg["alpha"] == 0.01].copy()
    regimes = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
    methods = ["Naive (lam=0)", "Unadjusted R0-CRC", "Weighted R0-CRC", "Mondrian CRC"]
    colors = ["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    x = np.arange(len(regimes))
    width = 0.20

    for i, (m, c) in enumerate(zip(methods, colors)):
        vals = []
        for reg in regimes:
            row = sub[(sub["regime"] == reg) & (sub["method"] == m)]
            vals.append(float(row["joint_risk"].iloc[0]) if len(row) > 0 else np.nan)
        ax.bar(x + (i - 1.5) * width, vals, width=width, label=m, color=c, alpha=0.9)

    ax.axhline(0.01, color="k", ls="--", lw=1.3, label=r"Target $\alpha = 0.01$")
    ax.axvspan(5.5, 6.5, color="#9467bd", alpha=0.10, label="Held-out R6 (no guarantee)")
    ax.set_xticks(x)
    ax.set_xticklabels(["R0\n(Nom)", "R1\n(Solar)", "R2\n($B_C$)", "R3\n(SRP)", "R4\n(Grav)", "R5\n(Comb)", "R6*\n(Held-out)"])
    ax.set_ylabel("Test joint unsafe-acceptance risk")
    ax.set_title("Distribution Shift Matrix Across Perturbation Regimes ($\\alpha = 0.01$)")
    ax.legend(ncol=3, loc="upper left")

    fig.tight_layout()
    out = OUT_DIR / "fig2_regime_shift_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_proposer_gate_ablation() -> Path:
    df5 = pd.read_parquet("results/phase5_summary_R0.parquet")
    proposers = ["P1_mlp", "P2_ppo", "P3_poly", "P4_analytic"]
    labels = ["P1 (MLP)", "P2 (PPO)", "P3 (Poly)", "P4 (Analytic)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(proposers))
    w = 0.22

    def _get(g_prefix, col):
        vals = []
        for p in proposers:
            sub = df5[(df5["proposer"] == p) & (df5["gate"].str.startswith(g_prefix))]
            vals.append(float(sub[col].iloc[0]) if len(sub) > 0 else np.nan)
        return vals

    for idx, (gp, lbl, col) in enumerate([
        ("Naive", "Naive ($\\lambda=0$)", "#7f7f7f"),
        ("DRO-CVaR", "DRO-CVaR (Ryu)", "#ff7f0e"),
        ("CRC (", "Single-CRC ($\\alpha=0.01$)", "#1f77b4"),
        ("Cascade-CRC", "Cascade-CRC ($\\alpha=0.02$)", "#2ca02c"),
    ]):
        ax1.bar(x + (idx - 1.5) * w, _get(gp, "joint_risk"), width=w, label=lbl, color=col, alpha=0.9)
        ax2.bar(x + (idx - 1.5) * w, _get(gp, "accept_rate"), width=w, label=lbl, color=col, alpha=0.9)

    ax1.axhline(0.02, color="#2ca02c", ls="--", lw=1.1, label=r"Cascade $\alpha=0.02$")
    ax1.axhline(0.01, color="#1f77b4", ls=":", lw=1.1, label=r"Single $\alpha=0.01$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Test joint unsafe-acceptance risk")
    ax1.set_title("A. Unsafe Risk Across Proposers & Gates (R0)")
    ax1.legend(loc="upper right", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Autonomous delivery / acceptance rate")
    ax2.set_ylim(0, 1.08)
    ax2.set_title("B. Autonomous Delivery Rate (Cascade Recovers Rejections)")
    ax2.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    out = OUT_DIR / "fig3_proposer_gate_ablation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_fault_sweeps() -> Path:
    df_f = pd.read_parquet("results/phase6_fault_sweeps.parquet")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    panels = [
        ("thrust_scale", "Thrust magnitude scale", (0.5, 1.2)),
        ("pointing_deg", "Pointing error (deg)", (0.0, 10.0)),
        ("cov_scale", "Covariance std mis-scaling (x)", (0.5, 3.0)),
        ("missed_prob", "Missed-burn probability", (0.0, 0.01)),
    ]

    for ax, (ftype, xlabel, (lo, hi)) in zip(axes.flat, panels):
        sub = df_f[df_f["fault_type"] == ftype].sort_values("fault_value")
        ax.axvspan(lo, hi, color="#2ca02c", alpha=0.10, label="Declared envelope")
        ax.plot(sub["fault_value"], sub["naive_joint_risk"], "s--", color="#7f7f7f", label="Naive ($\\lambda=0$)")
        ax.plot(sub["fault_value"], sub["crc_joint_risk"], "o-", color="#1f77b4", lw=2.0, label="R0-CRC ($\\alpha=0.01$)")
        ax.axhline(0.01, color="#d62728", ls=":", lw=1.2, label=r"$\alpha = 0.01$")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test joint risk")
        ax.set_title(f"Fault Sweep: {xlabel}")
        ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    out = OUT_DIR / "fig4_fault_sweeps.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5_latency_cdf() -> Path:
    df_lat = pd.read_parquet("results/phase7_latency_samples.parquet")
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    colors = {"P1_mlp": "#1f77b4", "P2_ppo": "#2ca02c", "P3_poly": "#ff7f0e", "P4_analytic": "#9467bd"}
    for pname in ["P2_ppo", "P1_mlp", "P3_poly", "P4_analytic"]:
        vals = np.sort(df_lat[df_lat["proposer"] == pname]["latency_ms"].to_numpy())
        ys = np.linspace(0, 1, len(vals))
        ax.plot(vals, ys, lw=2.0, color=colors[pname], label=f"{pname} (p99={np.percentile(vals, 99):.1f} ms)")
    for dl, ls in [(15.0, ":"), (25.0, "--"), (50.0, "-.")]:
        ax.axvline(dl, color="#d62728", ls=ls, lw=1.2, alpha=0.75, label=f"Deadline {int(dl)} ms")
    ax.set_xlabel("End-to-end runtime path latency (ms)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Runtime Path Latency Distribution (Proposer + G0–G2 + Refiner + Fallback)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out = OUT_DIR / "fig5_latency_cdf.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = [
        make_fig1_residuals_and_risk_vs_alpha(),
        make_fig2_regime_shift_matrix(),
        make_fig3_proposer_gate_ablation(),
        make_fig4_fault_sweeps(),
        make_fig5_latency_cdf(),
    ]
    for f in figs:
        print(f"Saved figure: {f}", flush=True)


if __name__ == "__main__":
    main()
