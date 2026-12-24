"""Generate publication-ready figures directly from verified Phase 2 & Phase 3 saved outputs.

Reads ONLY saved JSON/Parquet outputs:
  - results/validation_propagator_orekit.parquet
  - results/validation_2d_vs_3d_mc.parquet
  - results/phase3_full/phase3_summary_locked_spec.json
  - results/phase3_full/phase3_summary_narrow_sensitivity_pmiss_0.001.json
  - results/phase7_latency_samples_locked_spec.parquet

Saves 300-DPI PNGs into both results/figures/ and paper/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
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

RES_FIG_DIR = Path("results/figures")
PAPER_FIG_DIR = Path("paper/figures")


def _save_both(fig: plt.Figure, filename: str) -> Path:
    RES_FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = RES_FIG_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    shutil.copy2(out, PAPER_FIG_DIR / filename)
    plt.close(fig)
    return out


def make_fig1_validation_orekit_mc() -> Path:
    df_o = pd.read_parquet("results/validation_propagator_orekit.parquet")
    df_mc = pd.read_parquet("results/validation_2d_vs_3d_mc.parquet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Left: Orekit 13.1 position residual boxplot (log y-axis)
    modes = ["two_body", "j2", "j2_j3_j4_c22", "j2_drag_500km"]
    labels = ["Two-body", "$J_2$", "$J_2+J_3+J_4$\n$+C_{22}/S_{22}$", "$J_2$ + Drag\n(500 km)"]
    data_o = [df_o[df_o["mode"] == m]["pos_err_m"].to_numpy() for m in modes]
    bp = ax1.boxplot(data_o, tick_labels=labels, patch_artist=True, showfliers=True)
    colors = ["#4c78a8", "#72b7b2", "#54a24b", "#f58518"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax1.set_yscale("log")
    ax1.set_ylabel("Position residual vs. Orekit 13.1 (m)")
    ax1.set_title("A. Reference Propagator vs. Orekit 13.1 (n=50, 1–12 h)")
    ax1.axhline(0.03, color="k", ls="--", lw=1.0, alpha=0.6, label="3 cm reference line")
    ax1.legend(loc="upper left")

    # Right: 2D B-plane Pc vs 3D rectilinear MC across 1,050 cases
    nom = df_mc[df_mc["stratum"] == "nominal_kelvins"]
    low = df_mc[df_mc["stratum"] == "low_vrel"]
    floor = 1e-6
    ax2.scatter(
        np.clip(nom["pc_2d"], floor, 1.0),
        np.clip(nom["pc_3d_mc"], floor, 1.0),
        s=12, alpha=0.55, color="#1f77b4", label=f"Nominal Kelvins (n={len(nom)})",
    )
    ax2.scatter(
        np.clip(low["pc_2d"], floor, 1.0),
        np.clip(low["pc_3d_mc"], floor, 1.0),
        s=18, alpha=0.75, marker="^", color="#d62728", label=f"Low $v_{{\\mathrm{{rel}}}}$ 50–1000 m/s (n={len(low)})",
    )
    grid = np.logspace(-6, 0, 200)
    ax2.plot(grid, grid, "k--", lw=1.2, label="$P_{c,\\mathrm{3D}} = P_{c,\\mathrm{2D}}$")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(floor, 0.5)
    ax2.set_ylim(floor, 0.5)
    ax2.set_xlabel("2D Encounter-Plane $P_c$")
    ax2.set_ylabel("3D Rectilinear Monte Carlo $P_c$ (200k draws)")
    ax2.set_title("B. 2D vs. 3D Linear MC Collision Probability (n=1,050)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    return _save_both(fig, "fig1_validation_orekit_mc.png")


def make_fig2_matched_risk_dv() -> Path:
    d_lock = json.loads(Path("results/phase3_full/phase3_summary_locked_spec.json").read_text())["part_a"]
    d_narr = json.loads(Path("results/phase3_full/phase3_summary_narrow_sensitivity_pmiss_0.001.json").read_text())["part_a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    def _plot_panel(ax, pa: dict, title: str):
        # Fixed along-track (+T) heuristic baseline (0.10-1.00 m/s, no AI/gate/backup)
        fpt_keys = ["FixedPlusT_0.10", "FixedPlusT_0.20", "FixedPlusT_0.36", "FixedPlusT_0.60", "FixedPlusT_1.00"]
        if all(k in pa for k in fpt_keys):
            fpt_x = [pa[k]["total_risk"]["mean"] for k in fpt_keys]
            fpt_y = [pa[k]["mean_dv"]["mean"] for k in fpt_keys]
            ax.plot(fpt_x, fpt_y, "s--", color="#1f77b4", lw=1.8, ms=6, label=r"Fixed $+T$ (0.10–1.00 m/s)")

        # Fixed-target curve
        ft_keys = ["FixedTarget_1e-5", "FixedTarget_1e-6", "FixedTarget_1e-7", "FixedTarget_1e-8"]
        ft_x = [pa[k]["total_risk"]["mean"] for k in ft_keys]
        ft_y = [pa[k]["mean_dv"]["mean"] for k in ft_keys]
        ax.plot(ft_x, ft_y, "o-", color="#7f7f7f", lw=1.6, ms=6, label="Fixed-target $P_3$ ($10^{-5}$–$10^{-8}$)")

        # Robust CAM points
        for k, lbl, mk in [
            ("RobustCAM_a0.01_a0.01", r"Robust CAM ($\alpha=0.01$)", "s"),
            ("RobustCAM_a0.05_a0.05", r"Robust CAM ($\alpha=0.05$)", "D"),
        ]:
            ax.errorbar(
                pa[k]["total_risk"]["mean"], pa[k]["mean_dv"]["mean"],
                xerr=[[pa[k]["total_risk"]["mean"] - pa[k]["total_risk"]["p05"]], [pa[k]["total_risk"]["p95"] - pa[k]["total_risk"]["mean"]]],
                yerr=[[pa[k]["mean_dv"]["mean"] - pa[k]["mean_dv"]["p05"]], [pa[k]["mean_dv"]["p95"] - pa[k]["mean_dv"]["mean"]]],
                fmt=mk, color="#ff7f0e", ms=7, capsize=3, label=lbl,
            )

        # Single-stage CRC curve (alpha = 0.01, 0.02, 0.05)
        s_keys = ["SingleStage_CRC_a0.01", "SingleStage_CRC_a0.02", "SingleStage_CRC_a0.05"]
        s_x = [pa[k]["total_risk"]["mean"] for k in s_keys]
        s_y = [pa[k]["mean_dv"]["mean"] for k in s_keys]
        s_xerr = [[pa[k]["total_risk"]["mean"] - pa[k]["total_risk"]["p05"] for k in s_keys],
                  [pa[k]["total_risk"]["p95"] - pa[k]["total_risk"]["mean"] for k in s_keys]]
        s_yerr = [[pa[k]["mean_dv"]["mean"] - pa[k]["mean_dv"]["p05"] for k in s_keys],
                  [pa[k]["mean_dv"]["p95"] - pa[k]["mean_dv"]["mean"] for k in s_keys]]
        ax.errorbar(s_x, s_y, xerr=s_xerr, yerr=s_yerr, fmt="^-", color="#d62728", lw=1.8, ms=7, capsize=3,
                    label=r"Single-stage CRC ($\alpha \in \{0.01,0.02,0.05\}$)")

        # 3-stage Cascade CRC curve (alpha = 0.01, 0.02, 0.05)
        c_keys = ["Cascade3_CRC_a0.01", "Cascade3_CRC_a0.02", "Cascade3_CRC_a0.05"]
        c_x = [pa[k]["total_risk"]["mean"] for k in c_keys]
        c_y = [pa[k]["mean_dv"]["mean"] for k in c_keys]
        c_xerr = [[pa[k]["total_risk"]["mean"] - pa[k]["total_risk"]["p05"] for k in c_keys],
                  [pa[k]["total_risk"]["p95"] - pa[k]["total_risk"]["mean"] for k in c_keys]]
        c_yerr = [[pa[k]["mean_dv"]["mean"] - pa[k]["mean_dv"]["p05"] for k in c_keys],
                  [pa[k]["mean_dv"]["p95"] - pa[k]["mean_dv"]["mean"] for k in c_keys]]
        ax.errorbar(c_x, c_y, xerr=c_xerr, yerr=c_yerr, fmt="P-", color="#2ca02c", lw=2.0, ms=8, capsize=3,
                    label=r"Cascade-CRC ($\alpha \in \{0.01,0.02,0.05\}$)")

        ax.axvline(0.01, color="k", ls=":", lw=1.0, alpha=0.6)
        ax.axvline(0.05, color="k", ls="--", lw=1.0, alpha=0.5)
        ax.set_xscale("log")
        ax.set_xlim(0.0008, 0.55)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Total Executed Risk (incl. escalations, log scale)")
        ax.set_ylabel(r"Mean Executed $\|\Delta v\|$ (m/s)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.5)

    _plot_panel(ax1, d_lock, "A. Locked Fault Envelope ($p_{\\mathrm{miss}}=0.01$, 20 seeds)")
    _plot_panel(ax2, d_narr, "B. Narrow Sensitivity Envelope ($p_{\\mathrm{miss}}=0.001$, 20 seeds)")

    fig.tight_layout()
    return _save_both(fig, "fig2_matched_risk_dv.png")


def make_fig3_onboard_shift_mitigation() -> Path:
    d_lock = json.loads(Path("results/phase3_full/phase3_summary_locked_spec.json").read_text())
    det = d_lock["detector"]
    pb = d_lock["part_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Left: Onboard 1-orbit OD shift detector AUROC across R1-R6
    regs_det = ["R1", "R2", "R3", "R4", "R5", "R6"]
    aurocs = [det[r]["auroc_vs_R0"] for r in regs_det]
    bar_colors = ["#aec7e8", "#aec7e8", "#aec7e8", "#ff7f0e", "#d62728", "#9467bd"]
    bars = ax1.bar(regs_det, aurocs, color=bar_colors, edgecolor="k", lw=0.6, alpha=0.9)
    ax1.axhline(0.5, color="k", ls="--", lw=1.0, alpha=0.6, label="Random chance (0.50)")
    for b, val in zip(bars, aurocs):
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("AUROC vs. nominal $R_0$")
    ax1.set_xticks(range(len(regs_det)))
    ax1.set_xticklabels(["R1\n(Grav)", "R2\n($B_C$)", "R3\n(SRP)", "R4\n(3x Drag)", "R5\n(Storm)", "R6*\n(Diurnal)"])
    ax1.set_title("A. Onboard 1-Orbit GNSS-vs-$J_2$ Shift Detector")
    ax1.legend(loc="upper left")

    # Right: 20-seed gated risk across R0, R2, R5, R6 at alpha=0.02
    regs_g = ["R0", "R2", "R5", "R6"]
    methods = [
        ("Unadjusted_R0_CRC", "Unadjusted $R_0$-CRC", "#d62728"),
        ("Weighted_CDM_Only", "Weighted CRC (CDM only)", "#ff7f0e"),
        ("Onboard_Shift_Adaptive", "Onboard Shift-Adaptive", "#2ca02c"),
        ("Oracle_Mondrian_CRC", "Oracle Mondrian (ref.)", "#1f77b4"),
    ]
    x = np.arange(len(regs_g))
    w = 0.19
    for idx, (mk, lbl, c) in enumerate(methods):
        means, lo_err, hi_err = [], [], []
        for reg in regs_g:
            key = f"{reg}_{mk}"
            if key in pb:
                g = pb[key]["gated_risk"]
                means.append(g["mean"])
                lo_err.append(g["mean"] - g["p05"])
                hi_err.append(g["p95"] - g["mean"])
            else:
                means.append(np.nan); lo_err.append(0.0); hi_err.append(0.0)
        ax2.bar(
            x + (idx - 1.5) * w, means, width=w, color=c, alpha=0.88, label=lbl,
            yerr=[lo_err, hi_err], capsize=2.5, error_kw={"lw": 0.9},
        )
    ax2.axhline(0.02, color="k", ls="--", lw=1.2, label=r"Target $\alpha = 0.02$")
    ax2.axvspan(2.5, 3.5, color="#9467bd", alpha=0.10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["R0\n(Nom)", "R2\n($B_C$)", "R5\n(Storm)", "R6*\n(Held-out)"])
    ax2.set_ylim(0.0, 0.078)
    ax2.set_ylabel("Gated Joint Risk (mean & 90% interval)")
    ax2.set_title("B. Shift Mitigation Without Oracle Labels ($\\alpha=0.02$, 20 seeds)")
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2)

    fig.tight_layout()
    return _save_both(fig, "fig3_onboard_shift_mitigation.png")


def make_fig4_unified_latency_cdf() -> Path:
    df = pd.read_parquet("results/phase7_latency_samples_locked_spec.parquet")
    s_df = pd.read_parquet("results/phase7_latency_summary_locked_spec.parquet").set_index("proposer")
    n_per_prop = len(df[df["proposer"] == "P1_mlp"])
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    for pname, color, nice in [
        ("P1_mlp", "#1f77b4", "$P_1$ (MLP"),
        ("P2_ppo", "#2ca02c", "$P_2$ (PPO"),
        ("P3_poly", "#d62728", "$P_3$ (Cold Poly"),
        ("P4_analytic", "#ff7f0e", "$P_4$ (Analytic"),
    ]:
        lam_val = float(s_df.loc[pname, "lam_A"])
        lam_s = r"\infty" if np.isinf(lam_val) else f"{lam_val:.2f}"
        label = f"{nice}, $\\hat{{\\lambda}}_A={lam_s}$)"
        vals = np.sort(df[df["proposer"] == pname]["latency_ms"].to_numpy())
        ys = np.linspace(0, 1, len(vals))
        ax.plot(vals, ys, lw=2.0, color=color, label=label)

    for dl, ls in [(15.0, ":"), (25.0, "-."), (50.0, "--")]:
        ax.axvline(dl, color="k", ls=ls, lw=1.1, alpha=0.65, label=f"{int(dl)} ms deadline")

    ax.set_xlabel("End-to-end runtime path latency (ms)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title(f"Unified-Cascade Runtime Latency CDF ($x86\\_64$, Locked Envelope, $n={n_per_prop}$)")
    ax.set_xlim(0.0, 108.0)
    ax.legend(loc="lower right", ncol=2, fontsize=8.0)

    fig.tight_layout()
    return _save_both(fig, "fig4_unified_latency_cdf.png")


def main() -> None:
    # Remove obsolete pre-fix figures from paper/figures/ so only verified figures remain
    for old in PAPER_FIG_DIR.glob("*.png"):
        old.unlink()
    outs = [
        make_fig1_validation_orekit_mc(),
        make_fig2_matched_risk_dv(),
        make_fig3_onboard_shift_mitigation(),
        make_fig4_unified_latency_cdf(),
    ]
    for p in outs:
        print(f"Saved -> {p} (and copied to {PAPER_FIG_DIR / p.name})")


if __name__ == "__main__":
    main()
