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
from matplotlib.patches import FancyBboxPatch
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


def make_fig0_rta_architecture() -> Path:
    """Publication-grade block diagram of the 3-stage RTA cascade & causal 1-orbit shift monitor."""
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#f8f9fa", ec="#2c3e50", lw=1.3, title_c="#1a252f", fs=8.8):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c, zorder=4)
            ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center",
                    fontsize=7.6, color="#34495e", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c, zorder=4)

    def arrow(x1, y1, x2, y2, lbl="", lx=None, ly=None, c="#2c3e50", ls="-", lw=1.3):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, linestyle=ls, mutation_scale=11),
            zorder=5,
        )
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 + 0.14 if ly is None else ly
            ax.text(
                tx, ty, lbl, ha="center", va="center", fontsize=7.3, color=c, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92), zorder=6,
            )

    # Title banner
    ax.text(6.1, 4.98, "Unified Proposer-Agnostic Runtime Assurance (RTA) Cascade & Causal Shift Monitor",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1a252f")

    # Left Inputs
    box(0.2, 2.30, 1.85, 1.05, "Conjunction Input", "CDM + State at $t_0$\n(Kelvins cov., $t_{\\mathrm{TCA}}$)", fc="#eef5fc", ec="#1f77b4")
    box(0.2, 3.70, 1.85, 0.90, "Prior-Orbit GNSS", "Causal $[t_0-5400\\,\\mathrm{s}, t_0]$\n(5 m GNSS noise)", fc="#f4ecf7", ec="#7d3c98")

    # Top Causal Shift Monitor
    box(2.55, 3.70, 2.75, 0.90, "Causal 1-Orbit OD Residual", "Onboard $J_2$ vs. GNSS at $t_0$\n(RTN, $\\|\\Delta r\\|$, $\\Delta\\varepsilon$, alt)", fc="#f4ecf7", ec="#7d3c98")
    box(5.85, 3.70, 2.70, 0.90, "Mahalanobis Shift Detector", "Fit on nominal $R_0$ only\n(Zero oracle regime labels)", fc="#f4ecf7", ec="#7d3c98")

    arrow(2.05, 4.15, 2.55, 4.15, c="#7d3c98")
    arrow(5.30, 4.15, 5.85, 4.15, c="#7d3c98")

    # Main 3-stage cascade row (y=2.30)
    box(2.55, 2.30, 2.00, 1.05, "Stage A: Proposer", "$P_1$ MLP / $P_2$ PPO\n$P_3$ Poly / $P_4$ Analytic", fc="#eafaf1", ec="#1e8449")
    box(4.95, 2.30, 2.05, 1.05, "Stage B: Refiner", "Fault-aware 3D min-norm\n(iter $\\leq 6$, $1.5\\times$ cov.)", fc="#fef9e7", ec="#b7950b")
    box(7.40, 2.30, 2.05, 1.05, "Stage F: Fallback", "$\\lambda$-independent tangential\n(target $-22$, $1.5\\times$ cov.)", fc="#fef5e7", ec="#d35400")
    box(9.85, 2.30, 2.15, 1.05, "Stage E: Escalate", "Fault-aware safe burn\n+ ground flag (counted!)", fc="#fdedec", ec="#c0392b")

    # Independent G0/G1/G2 gate badges under Stages A, B, F
    box(2.55, 1.25, 2.00, 0.72, "$G_0$ + $G_1$ + $G_2(\\hat{\\lambda}_A)$", "$\\hat{p}_A + \\hat{\\lambda}_A \\leq -4$", fc="#e8f8f5", ec="#148f77", fs=8.3)
    box(4.95, 1.25, 2.05, 0.72, "$G_0$ + $G_1$ + $G_2(\\hat{\\lambda}_B)$", "$\\hat{p}_B + \\hat{\\lambda}_B \\leq -4$", fc="#fcf3cf", ec="#b7950b", fs=8.3)
    box(7.40, 1.25, 2.05, 0.72, "$G_0$ + $G_1$ + $G_2(\\hat{\\lambda}_F)$", "$\\hat{p}_F + \\hat{\\lambda}_F \\leq -4$", fc="#fdebd0", ec="#d35400", fs=8.3)

    # Arrows: Input -> Stage A -> Gate A -> Stage B -> Gate B -> Stage F -> Gate F -> Stage E
    arrow(2.05, 2.82, 2.55, 2.82)
    arrow(3.55, 2.30, 3.55, 1.97)
    arrow(4.55, 1.61, 4.95, 2.65, lbl="Reject", lx=4.75, ly=2.12, c="#c0392b")
    arrow(5.97, 2.30, 5.97, 1.97)
    arrow(7.00, 1.61, 7.40, 2.65, lbl="Reject", lx=7.20, ly=2.12, c="#c0392b")
    arrow(8.42, 2.30, 8.42, 1.97)
    arrow(9.45, 1.61, 9.85, 2.65, lbl="Reject", lx=9.65, ly=2.12, c="#c0392b")

    # Shift detector alarm -> Escalate
    arrow(8.55, 4.15, 10.92, 4.15, lbl="Shift Alarm (Storm $R_4$–$R_6$)", lx=9.85, ly=4.38, c="#7d3c98", ls="--")
    arrow(10.92, 4.15, 10.92, 3.35, c="#7d3c98", ls="--")

    # Execute outputs at bottom
    box(9.85, 0.22, 2.15, 0.72, "Executed Burn $\\Delta v$", "Total Risk & $\\|\\Delta v\\|$ count\nALL stages incl. Stage E", fc="#ebedef", ec="#2c3e50", fs=8.4)
    arrow(3.55, 1.25, 3.55, 0.58, lbl="Pass", lx=3.26, ly=0.92, c="#1e8449")
    arrow(5.97, 1.25, 5.97, 0.58, lbl="Pass", lx=5.68, ly=0.92, c="#1e8449")
    arrow(8.42, 1.25, 8.42, 0.58, lbl="Pass", lx=8.13, ly=0.92, c="#1e8449")
    ax.plot([3.55, 9.85], [0.58, 0.58], color="#1e8449", lw=1.4, zorder=4)
    arrow(9.40, 0.58, 9.85, 0.58, c="#1e8449")
    arrow(10.92, 2.30, 10.92, 0.94, lbl="Always", lx=11.35, ly=1.62, c="#c0392b")

    # Offline calibration box at bottom-left
    box(0.2, 0.22, 2.65, 0.78, "Offline Conformal Calibration", "CRC on disjoint cal. split\n$\\rightarrow (\\hat{\\lambda}_A, \\hat{\\lambda}_B, \\hat{\\lambda}_F)$", fc="#e8eef5", ec="#34495e", fs=8.2)
    arrow(2.70, 1.00, 2.70, 1.25, c="#34495e", ls=":")

    fig.tight_layout()
    return _save_both(fig, "fig0_rta_architecture.png")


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
        ("Weighted_CDM_Only", "Weighted (CDM only)", "#ff7f0e"),
        ("Onboard_Shift_Adaptive", "Shift-Adaptive (99%)", "#74c476"),
        ("Onboard_Shift_Adaptive_95", "Shift-Adaptive (95%)", "#1e8449"),
        ("Oracle_Mondrian_CRC", "Oracle Mondrian (ref.)", "#1f77b4"),
    ]
    x = np.arange(len(regs_g))
    w = 0.16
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
            x + (idx - 2.0) * w, means, width=w, color=c, alpha=0.90, label=lbl,
            yerr=[lo_err, hi_err], capsize=2.2, error_kw={"lw": 0.85},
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
        make_fig0_rta_architecture(),
        make_fig1_validation_orekit_mc(),
        make_fig2_matched_risk_dv(),
        make_fig3_onboard_shift_mitigation(),
        make_fig4_unified_latency_cdf(),
    ]
    for p in outs:
        print(f"Saved -> {p} (and copied to {PAPER_FIG_DIR / p.name})")


if __name__ == "__main__":
    main()
