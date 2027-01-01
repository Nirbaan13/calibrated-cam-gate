"""Generate ALL numerical macros and LaTeX tables for paper/main.tex from saved outputs.

Reads ONLY saved JSON/Parquet/YAML artifacts produced by our verified Phase 2 & Phase 3
experiments:
  - experiments/configs/kelvins_stats.yaml
  - results/validation_propagator_orekit.json
  - results/validation_2d_vs_3d_mc.parquet
  - results/phase3_full/phase3_summary_locked_spec.json
  - results/phase3_full/phase3_summary_narrow_sensitivity_pmiss_0.001.json
  - results/cascade_summary_R0_locked_spec.parquet
  - results/calibrated_lambdas_locked_spec.json
  - results/phase7_latency_summary_locked_spec.parquet
  - results/hardware/latency_summary_arm64_locked_spec.json

Writes:
  - paper/generated_metrics.tex (LaTeX macros for prose numbers)
  - paper/table_validation.tex  (Orekit + 1,050-case 3D-MC validation table)
  - paper/table_parta.tex       (20-seed baselines incl. Fixed +T & all alphas 0.01/0.02/0.05)
  - paper/table_partb.tex       (20-seed strictly causal onboard shift indicators across R0-R6)
  - paper/table_phase5_7.tex    (Unified Kelvins Phase 5 & Phase 7 x86_64/ARM64 latency)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def _fmt_interval(d: dict[str, float], digits: int = 4, pct: bool = False) -> str:
    scale = 100.0 if pct else 1.0
    suf = r"\%" if pct else ""
    return f"{d['mean']*scale:.{digits}f}{suf} [{d['p05']*scale:.{digits}f}, {d['p95']*scale:.{digits}f}]"


def _fmt_num(x: float, digits: int = 2) -> str:
    if np.isinf(x):
        return r"$\infty$"
    return f"{x:.{digits}f}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "paper"

    kelvins = yaml.safe_load((root / "experiments/configs/kelvins_stats.yaml").read_text())
    orekit = json.loads((root / "results/validation_propagator_orekit.json").read_text())
    mc_df = pd.read_parquet(root / "results/validation_2d_vs_3d_mc.parquet")
    p3_lock = json.loads((root / "results/phase3_full/phase3_summary_locked_spec.json").read_text())
    p3_narr = json.loads((root / "results/phase3_full/phase3_summary_narrow_sensitivity_pmiss_0.001.json").read_text())
    p5_df = pd.read_parquet(root / "results/cascade_summary_R0_locked_spec.parquet")
    p7_df = pd.read_parquet(root / "results/phase7_latency_summary_locked_spec.parquet")
    arm_df = pd.DataFrame(json.loads((root / "results/hardware/latency_summary_arm64_locked_spec.json").read_text()))

    # Compute exact null-SE 3-sigma consistency directly from saved 3D-MC parquet
    n_mc = 200_000
    se_null = np.sqrt(np.clip(mc_df["pc_2d"] * (1.0 - mc_df["pc_2d"]) / n_mc, 1e-16, None))
    mc_df["z_null"] = np.abs(mc_df["pc_2d"] - mc_df["pc_3d_mc"]) / se_null
    mc_df["consistent_3s"] = np.abs(mc_df["pc_2d"] - mc_df["pc_3d_mc"]) <= (3.0 * se_null + 3.0 / n_mc)

    mc_nom = mc_df[mc_df["stratum"] == "nominal_kelvins"]
    mc_low = mc_df[mc_df["stratum"] == "low_vrel"]
    mc_vlow = mc_df[(mc_df["stratum"] == "low_vrel") & (mc_df["v_rel_km_s"] < 0.2)]

    # ---------------- 1. Prose Macros ----------------
    pa_l = p3_lock["part_a"]
    pa_n = p3_narr["part_a"]
    pb_l = p3_lock["part_b"]
    det_l = p3_lock["detector"]

    # Ratios vs Fixed +T derived directly from saved JSON values
    ft36_vs_casc1_ratio = pa_l["FixedPlusT_0.36"]["mean_dv"]["mean"] / pa_l["Cascade3_CRC_a0.01"]["mean_dv"]["mean"]
    ft20_vs_casc5_sav_pct = 100.0 * (1.0 - pa_l["Cascade3_CRC_a0.05"]["mean_dv"]["mean"] / pa_l["FixedPlusT_0.20"]["mean_dv"]["mean"])
    narr_ft20_vs_casc1_sav_pct = 100.0 * (1.0 - pa_n["Cascade3_CRC_a0.01"]["mean_dv"]["mean"] / pa_n["FixedPlusT_0.20"]["mean_dv"]["mean"])

    p5_p1 = p5_df[p5_df["proposer"] == "P1_mlp"].iloc[0]
    p5_p2 = p5_df[p5_df["proposer"] == "P2_ppo"].iloc[0]
    p5_p3 = p5_df[p5_df["proposer"] == "P3_poly"].iloc[0]
    p5_p4 = p5_df[p5_df["proposer"] == "P4_analytic"].iloc[0]

    p7_p1 = p7_df[p7_df["proposer"] == "P1_mlp"].iloc[0]
    p7_p2 = p7_df[p7_df["proposer"] == "P2_ppo"].iloc[0]
    p7_p3 = p7_df[p7_df["proposer"] == "P3_poly"].iloc[0]
    p7_p4 = p7_df[p7_df["proposer"] == "P4_analytic"].iloc[0]

    arm_p1 = arm_df[arm_df["proposer"] == "P1_mlp"].iloc[0]
    arm_p2 = arm_df[arm_df["proposer"] == "P2_ppo"].iloc[0]
    arm_p3 = arm_df[arm_df["proposer"] == "P3_poly"].iloc[0]
    arm_p4 = arm_df[arm_df["proposer"] == "P4_analytic"].iloc[0]

    macros = {
        # Kelvins dataset stats
        "KelvinsCDMs": f"{kelvins['total_cdms']:,}",
        "KelvinsEvents": f"{kelvins['total_events']:,}",
        "KelvinsLEO": f"{kelvins['leo_events']:,}",
        # Orekit validation
        "OrekitOrbits": str(orekit["n_orbits"]),
        "OrekitHighGravMedM": f"{orekit['modes']['j2_j3_j4_c22']['pos_err_median_m']:.4f}",
        "OrekitHighGravMaxM": f"{orekit['modes']['j2_j3_j4_c22']['pos_err_max_m']:.4f}",
        "OrekitDragMedM": f"{orekit['modes']['j2_drag_500km']['pos_err_median_m']:.4f}",
        "OrekitDragMaxM": f"{orekit['modes']['j2_drag_500km']['pos_err_max_m']:.4f}",
        # 3D MC validation
        "MCTotalCases": f"{len(mc_df):,}",
        "MCNomCases": f"{len(mc_nom):,}",
        "MCLowCases": f"{len(mc_low):,}",
        "MCVLowCases": f"{len(mc_vlow):,}",
        "MCNomConsistPct": f"{100.0 * mc_nom['consistent_3s'].mean():.1f}",
        "MCLowConsistPct": f"{100.0 * mc_low['consistent_3s'].mean():.1f}",
        "MCNomMedZ": f"{mc_nom['z_null'].median():.2f}",
        "MCLowMedZ": f"{mc_low['z_null'].median():.2f}",
        # Phase 3 scale metadata
        "PThreePool": f"{p3_lock['n_base_pool']:,}",
        "PThreeCal": f"{p3_lock['n_base_pool'] // 2:,}",
        "PThreeShiftPerReg": f"{p3_lock['n_shift_per_regime']:,}",
        "PThreeSeeds": str(p3_lock["n_cal_seeds"]),
        # Part A locked_spec
        "LockFixFiveRisk": f"{100.0 * pa_l['FixedTarget_1e-5']['total_risk']['mean']:.1f}",
        "LockFixEightRisk": f"{100.0 * pa_l['FixedTarget_1e-8']['total_risk']['mean']:.1f}",
        "LockRobOneRisk": f"{100.0 * pa_l['RobustCAM_a0.01_a0.01']['total_risk']['mean']:.1f}",
        "LockFtTwoRisk": f"{pa_l['FixedPlusT_0.20']['total_risk']['mean']:.4f}",
        "LockFtThreeSixRisk": f"{pa_l['FixedPlusT_0.36']['total_risk']['mean']:.4f}",
        "LockFtSixRisk": f"{pa_l['FixedPlusT_0.60']['total_risk']['mean']:.4f}",
        "LockFtRatioOne": f"{ft36_vs_casc1_ratio:.2f}",
        "LockFtSavFivePct": f"{ft20_vs_casc5_sav_pct:.0f}",
        "LockCascOneTotalRisk": f"{pa_l['Cascade3_CRC_a0.01']['total_risk']['mean']:.4f}",
        "LockCascOneGatedRisk": f"{pa_l['Cascade3_CRC_a0.01']['gated_risk']['mean']:.4f}",
        "LockCascOneDV": f"{pa_l['Cascade3_CRC_a0.01']['mean_dv']['mean']:.4f}",
        "LockCascOneAccAPct": f"{100.0 * pa_l['Cascade3_CRC_a0.01']['accept_A_rate']['mean']:.1f}",
        "LockCascOneEscPct": f"{100.0 * pa_l['Cascade3_CRC_a0.01']['escalate_rate']['mean']:.1f}",
        "LockCascTwoTotalRisk": f"{pa_l['Cascade3_CRC_a0.02']['total_risk']['mean']:.4f}",
        "LockCascTwoDV": f"{pa_l['Cascade3_CRC_a0.02']['mean_dv']['mean']:.4f}",
        "LockCascTwoAccAPct": f"{100.0 * pa_l['Cascade3_CRC_a0.02']['accept_A_rate']['mean']:.1f}",
        "LockCascFiveRisk": f"{pa_l['Cascade3_CRC_a0.05']['total_risk']['mean']:.4f}",
        "LockCascFiveDV": f"{pa_l['Cascade3_CRC_a0.05']['mean_dv']['mean']:.4f}",
        "LockCascFiveAccAPct": f"{100.0 * pa_l['Cascade3_CRC_a0.05']['accept_A_rate']['mean']:.1f}",
        "LockSingOneRisk": f"{pa_l['SingleStage_CRC_a0.01']['total_risk']['mean']:.4f}",
        "LockSingOneDV": f"{pa_l['SingleStage_CRC_a0.01']['mean_dv']['mean']:.4f}",
        "LockSingFiveRisk": f"{pa_l['SingleStage_CRC_a0.05']['total_risk']['mean']:.4f}",
        "LockSingFiveDV": f"{pa_l['SingleStage_CRC_a0.05']['mean_dv']['mean']:.4f}",
        "LockNoGatePOneRisk": f"{pa_l['FaultAware_P1_NoGate']['total_risk']['mean']:.4f}",
        "LockNoGatePOneDV": f"{pa_l['FaultAware_P1_NoGate']['mean_dv']['mean']:.4f}",
        "LockNoGateRefRisk": f"{pa_l['FaultAware_Refiner_NoGate']['total_risk']['mean']:.4f}",
        "LockNoGateRefDV": f"{pa_l['FaultAware_Refiner_NoGate']['mean_dv']['mean']:.4f}",
        # Part A narrow_sensitivity
        "NarrCascOneRisk": f"{pa_n['Cascade3_CRC_a0.01']['total_risk']['mean']:.4f}",
        "NarrCascOneDV": f"{pa_n['Cascade3_CRC_a0.01']['mean_dv']['mean']:.4f}",
        "NarrCascOneAccAPct": f"{100.0 * pa_n['Cascade3_CRC_a0.01']['accept_A_rate']['mean']:.1f}",
        "NarrFtTwoRisk": f"{pa_n['FixedPlusT_0.20']['total_risk']['mean']:.4f}",
        "NarrFtSavOnePct": f"{narr_ft20_vs_casc1_sav_pct:.0f}",
        # Part B causal onboard shift detector
        "DetAurocRFour": f"{det_l['R4']['auroc_vs_R0']:.3f}",
        "DetAurocRFive": f"{det_l['R5']['auroc_vs_R0']:.3f}",
        "DetAurocRSix": f"{det_l['R6']['auroc_vs_R0']:.3f}",
        "DetFlagNineFiveRFive": f"{100.0 * det_l['R5']['flag_rate_95']:.1f}",
        "DetAurocROne": f"{det_l['R1']['auroc_vs_R0']:.3f}",
        "DetAurocRTwo": f"{det_l['R2']['auroc_vs_R0']:.3f}",
        "DetAurocRThree": f"{det_l['R3']['auroc_vs_R0']:.3f}",
        "ShiftRFiveUnadjGated": f"{pb_l['R5_Unadjusted_R0_CRC']['gated_risk']['mean']:.4f}",
        "ShiftRFiveCDMGated": f"{pb_l['R5_Weighted_CDM_Only']['gated_risk']['mean']:.4f}",
        "ShiftRFiveAdaptGated": f"{pb_l['R5_Onboard_Shift_Adaptive']['gated_risk']['mean']:.4f}",
        "ShiftRFiveAdaptNineFiveGated": f"{pb_l['R5_Onboard_Shift_Adaptive_95']['gated_risk']['mean']:.4f}",
        "ShiftRSixUnadjGated": f"{pb_l['R6_Unadjusted_R0_CRC']['gated_risk']['mean']:.4f}",
        "ShiftRSixAdaptGated": f"{pb_l['R6_Onboard_Shift_Adaptive']['gated_risk']['mean']:.4f}",
        "ShiftRSixAdaptNineFiveGated": f"{pb_l['R6_Onboard_Shift_Adaptive_95']['gated_risk']['mean']:.4f}",
        "ShiftRZeroAdaptAcc": f"{100.0 * pb_l['R0_Onboard_Shift_Adaptive']['accept_rate']['mean']:.1f}",
        "ShiftRZeroAdaptNineFiveAcc": f"{100.0 * pb_l['R0_Onboard_Shift_Adaptive_95']['accept_rate']['mean']:.1f}",
        "ShiftRZeroOracleAcc": f"{100.0 * pb_l['R0_Oracle_Mondrian_CRC']['accept_rate']['mean']:.1f}",
        # Phase 5 & Phase 7 unified Kelvins cascade (x86_64 & ARM64)
        "PfivePOneAccAPct": f"{100.0 * p5_p1['accept_A_rate']:.1f}",
        "PfivePTwoAccAPct": f"{100.0 * p5_p2['accept_A_rate']:.1f}",
        "PfivePThreeAccAPct": f"{100.0 * p5_p3['accept_A_rate']:.1f}",
        "PfivePFourAccAPct": f"{100.0 * p5_p4['accept_A_rate']:.1f}",
        "PfivePOneDV": f"{p5_p1['mean_dv_executed']:.4f}",
        "PfivePTwoDV": f"{p5_p2['mean_dv_executed']:.4f}",
        "PfivePThreeDV": f"{p5_p3['mean_dv_executed']:.4f}",
        "LatPOneMeanMs": f"{p7_p1['mean_ms']:.2f}",
        "LatPOnePnnMs": f"{p7_p1['p99_ms']:.2f}",
        "LatPTwoMeanMs": f"{p7_p2['mean_ms']:.2f}",
        "LatPTwoMedMs": f"{p7_p2['p50_ms']:.2f}",
        "LatPTwoPnnMs": f"{p7_p2['p99_ms']:.2f}",
        "LatPThreeMeanMs": f"{p7_p3['mean_ms']:.2f}",
        "LatPFourMeanMs": f"{p7_p4['mean_ms']:.2f}",
        "ArmPOneMeanMs": f"{arm_p1['mean_ms']:.2f}",
        "ArmPOnePnnMs": f"{arm_p1['p99_ms']:.2f}",
        "ArmPTwoMeanMs": f"{arm_p2['mean_ms']:.2f}",
        "ArmPTwoMedMs": f"{arm_p2['p50_ms']:.2f}",
        "ArmPTwoPnnMs": f"{arm_p2['p99_ms']:.2f}",
        "ArmPThreeMeanMs": f"{arm_p3['mean_ms']:.2f}",
        "ArmPFourMeanMs": f"{arm_p4['mean_ms']:.2f}",
    }

    lines = ["% Auto-generated by paper/generate_paper_macros.py — DO NOT EDIT MANUALLY."]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (out_dir / "generated_metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- 2. Table: Orekit + 3D MC Validation ----------------
    t_val = [
        "% Auto-generated by paper/generate_paper_macros.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Reference simulator validation: (top) numerical propagator vs.\ Orekit~13.1 across 50 LEO orbits (1--12\,h); (bottom) 2D encounter-plane $P_c$ vs.\ 3D rectilinear Monte Carlo (200{,}000 draws/case, 1{,}050 cases including low relative velocity).}",
        r"\label{tab:validation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Orekit Force Model ($n=50$) & Med.\ Pos.\ (m) & p95 Pos.\ (m) & Max Pos.\ (m) & Max Vel.\ (m/s) \\",
        r"\midrule",
    ]
    mode_labels = {
        "two_body": "Two-body",
        "j2": "$J_2$",
        "j2_j3_j4_c22": "$J_2+J_3+J_4+C_{22}/S_{22}$",
        "j2_drag_500km": r"$J_2$ + exponential drag (500\,km)",
    }
    for m_key, m_lbl in mode_labels.items():
        s = orekit["modes"][m_key]
        t_val.append(
            f"{m_lbl} & {s['pos_err_median_m']:.4f} & {s['pos_err_p95_m']:.4f} & "
            f"{s['pos_err_max_m']:.4f} & {s['vel_err_max_m_s']:.2e} \\\\"
        )
    t_val.extend([
        r"\midrule",
        r"3D-MC Stratum & $n$ & Within $3\sigma$ & Med.\ $|z|$ & p95 $|z|$ \\",
        r"\midrule",
    ])
    for lbl, sub in [
        (r"Nominal Kelvins ($1$--$15$\,km/s)", mc_nom),
        (r"Low $v_{\mathrm{rel}}$ ($50$--$1{,}000$\,m/s)", mc_low),
        (r"Very low $v_{\mathrm{rel}}$ ($50$--$200$\,m/s)", mc_vlow),
    ]:
        t_val.append(
            f"{lbl} & {len(sub)} & {100.0*sub['consistent_3s'].mean():.1f}\\% & "
            f"{sub['z_null'].median():.2f} & {np.percentile(sub['z_null'], 95):.2f} \\\\"
        )
    t_val.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_dir / "table_validation.tex").write_text("\n".join(t_val) + "\n", encoding="utf-8")

    # ---------------- 3. Table: Part A Baselines (incl. Fixed +T & ALL alphas) ----------------
    t_a = [
        "% Auto-generated by paper/generate_paper_macros.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Baselines (including blind fixed $+T$ along-track burns) vs.\ single-stage and 3-stage Cascade CRC across all $\alpha \in \{0.01, 0.02, 0.05\}$ over 20 calibration seeds ($n_{\mathrm{cal}}=3{,}000$, $n_{\mathrm{test}}=3{,}000$). Mean and 90\% [p05, p95] intervals reported for total executed risk (including escalations) and mean executed $\|\Delta v\|$.}",
        r"\label{tab:parta}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Envelope & Method & Total Exec.\ Risk [p05, p95] & Acc.\ A & Escalate & Mean Exec.\ $\|\Delta v\|$ (m/s) \\",
        r"\midrule",
    ]
    a_rows = [
        ("Locked spec", p3_lock["part_a"], [
            ("FixedTarget_1e-5", r"Fixed-target $P_3$ ($10^{-5}$)"),
            ("FixedTarget_1e-8", r"Fixed-target $P_3$ ($10^{-8}$)"),
            ("RobustCAM_a0.01_a0.01", r"Robust CAM ($\alpha=0.01$)"),
            ("FaultAware_P1_NoGate", r"Fault-aware $P_1$ (no $G_2$ gate)"),
            ("FaultAware_Refiner_NoGate", r"Fault-aware Refiner (no $G_2$ gate)"),
            ("FixedPlusT_0.10", r"Fixed $+T$ ($0.10$\,m/s)"),
            ("FixedPlusT_0.20", r"Fixed $+T$ ($0.20$\,m/s)"),
            ("FixedPlusT_0.36", r"Fixed $+T$ ($0.36$\,m/s)"),
            ("FixedPlusT_0.60", r"Fixed $+T$ ($0.60$\,m/s)"),
            ("FixedPlusT_1.00", r"Fixed $+T$ ($1.00$\,m/s)"),
            ("SingleStage_CRC_a0.01", r"Single-stage CRC ($\alpha=0.01$)"),
            ("SingleStage_CRC_a0.02", r"Single-stage CRC ($\alpha=0.02$)"),
            ("SingleStage_CRC_a0.05", r"Single-stage CRC ($\alpha=0.05$)"),
            ("Cascade3_CRC_a0.01", r"\textbf{Cascade-CRC ($\alpha=0.01$)}"),
            ("Cascade3_CRC_a0.02", r"\textbf{Cascade-CRC ($\alpha=0.02$)}"),
            ("Cascade3_CRC_a0.05", r"\textbf{Cascade-CRC ($\alpha=0.05$)}"),
        ]),
        ("Narrow sens.", p3_narr["part_a"], [
            ("FixedTarget_1e-8", r"Fixed-target $P_3$ ($10^{-8}$)"),
            ("RobustCAM_a0.01_a0.01", r"Robust CAM ($\alpha=0.01$)"),
            ("FaultAware_P1_NoGate", r"Fault-aware $P_1$ (no $G_2$ gate)"),
            ("FixedPlusT_0.10", r"Fixed $+T$ ($0.10$\,m/s)"),
            ("FixedPlusT_0.20", r"Fixed $+T$ ($0.20$\,m/s)"),
            ("FixedPlusT_0.36", r"Fixed $+T$ ($0.36$\,m/s)"),
            ("SingleStage_CRC_a0.01", r"Single-stage CRC ($\alpha=0.01$)"),
            ("Cascade3_CRC_a0.01", r"\textbf{Cascade-CRC ($\alpha=0.01$)}"),
            ("Cascade3_CRC_a0.02", r"Cascade-CRC ($\alpha=0.02$)"),
            ("Cascade3_CRC_a0.05", r"Cascade-CRC ($\alpha=0.05$)"),
        ]),
    ]
    for e_idx, (env_lbl, pa_dict, items) in enumerate(a_rows):
        if e_idx > 0:
            t_a.append(r"\midrule")
        for k, m_lbl in items:
            v = pa_dict[k]
            tr = _fmt_interval(v["total_risk"], 4)
            acca = f"{100.0 * v['accept_A_rate']['mean']:.1f}\\%"
            esc = f"{100.0 * v['escalate_rate']['mean']:.1f}\\%"
            dv = _fmt_interval(v["mean_dv"], 4)
            t_a.append(f"{env_lbl} & {m_lbl} & {tr} & {acca} & {esc} & {dv} \\\\")
    t_a.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_dir / "table_parta.tex").write_text("\n".join(t_a) + "\n", encoding="utf-8")

    # ---------------- 4. Table: Part B Causal Onboard Shift Indicators ----------------
    t_b = [
        "% Auto-generated by paper/generate_paper_macros.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Causal 1-orbit ($[t_0-5{,}400\,\mathrm{s},\,t_0]$) onboard-observable shift mitigation across regimes $R_0$--$R_6$ under the locked fault envelope ($\alpha=0.02$, 20 calibration seeds, $n_{\mathrm{cal}}=2{,}000$, $n_{\mathrm{test}}=2{,}000$/regime). Oracle Mondrian is shown only as an upper-bound reference (unavailable on held-out $R_6$).}",
        r"\label{tab:partb}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Regime (OD AUROC) & Method & Gated Risk [p05, p95] & Total Risk & Accept & Mean $\|\Delta v\|$ (m/s) \\",
        r"\midrule",
    ]
    for r_idx, reg in enumerate(["R0", "R2", "R5", "R6"]):
        if r_idx > 0:
            t_b.append(r"\midrule")
        auroc = det_l[reg]["auroc_vs_R0"]
        reg_lbl = f"${reg}$ ({auroc:.3f})" if reg != "R6" else f"${reg}^*$ ({auroc:.3f})"
        m_list = [
            ("Unadjusted_R0_CRC", r"Unadjusted $R_0$-CRC"),
            ("Weighted_CDM_Only", r"Weighted CRC (CDM only)"),
            ("Weighted_Onboard_OD", r"Weighted CRC (CDM + OD)"),
            ("Onboard_Shift_Adaptive", r"Onboard Shift-Adaptive (99\%)"),
            ("Onboard_Shift_Adaptive_95", r"\textbf{Onboard Shift-Adaptive (95\%)}"),
        ]
        if reg != "R6":
            m_list.append(("Oracle_Mondrian_CRC", r"Oracle Mondrian (ref.)"))
        for mk, mlbl in m_list:
            v = pb_l[f"{reg}_{mk}"]
            gr = _fmt_interval(v["gated_risk"], 4)
            tr = f"{v['total_risk']['mean']:.4f}"
            acc = f"{100.0 * v['accept_rate']['mean']:.1f}\\%"
            dv = f"{v['mean_dv']['mean']:.4f}"
            t_b.append(f"{reg_lbl} & {mlbl} & {gr} & {tr} & {acc} & {dv} \\\\")
    t_b.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_dir / "table_partb.tex").write_text("\n".join(t_b) + "\n", encoding="utf-8")

    # ---------------- 5. Table: Phase 5 & Phase 7 Unified Kelvins Cascade ----------------
    t_p57 = [
        "% Auto-generated by paper/generate_paper_macros.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Unified Kelvins-anchored cascade evaluation ($R_0$, locked fault envelope, $n_{\mathrm{cal}}=1{,}500$, $n_{\mathrm{test}}=1{,}500$, $\alpha=0.02$) and end-to-end wall-clock runtime latency on $x86\_64$ ($n=200$) and 2-core ARM64 (\texttt{t2a-standard-2}, $n=200$), loading calibrated thresholds from \texttt{calibrated\_\allowbreak lambdas\_\allowbreak locked\_\allowbreak spec.json}.}",
        r"\label{tab:phase57}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r" & & & & & & \multicolumn{3}{c}{$x86\_64$ ($n=200$)} & \multicolumn{3}{c}{ARM64 ($n=200$)} \\",
        r"\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
        r"Proposer & $\hat{\lambda}_A$ & Acc.\ A & Gated & Total & $\|\Delta v\|$ & Mean & p99 & Miss@50 & Mean & p99 & Miss@50 \\",
        r" & & Rate & Risk & Risk & (m/s) & (ms) & (ms) & ms & (ms) & (ms) & ms \\",
        r"\midrule",
    ]
    p_labels = {
        "P1_mlp": "$P_1$ (MLP)",
        "P2_ppo": "$P_2$ (PPO)",
        "P3_poly": "$P_3$ (Poly)",
        "P4_analytic": "$P_4$ (Analytic)",
    }
    p5_casc = p5_df[p5_df["gate"] == "Cascade-CRC (a=0.02)"]
    for pname in ("P1_mlp", "P2_ppo", "P3_poly", "P4_analytic"):
        r5 = p5_casc[p5_casc["proposer"] == pname].iloc[0]
        r7 = p7_df[p7_df["proposer"] == pname].iloc[0]
        ra = arm_df[arm_df["proposer"] == pname].iloc[0]
        lam_s = _fmt_num(float(r7["lam_A"]), 2)
        t_p57.append(
            f"{p_labels[pname]} & {lam_s} & {100.0*r5['accept_A_rate']:.1f}\\% & "
            f"{r5['gated_joint_risk']:.4f} & {r5['total_executed_risk']:.4f} & "
            f"{r5['mean_dv_executed']:.4f} & {r7['mean_ms']:.2f} & {r7['p99_ms']:.2f} & {100.0*r7['miss_50ms']:.1f}\\% & "
            f"{ra['mean_ms']:.2f} & {ra['p99_ms']:.2f} & {100.0*ra['miss_50ms']:.1f}\\% \\\\"
        )
    t_p57.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_dir / "table_phase5_7.tex").write_text("\n".join(t_p57) + "\n", encoding="utf-8")

    print(f"Generated {len(macros)} LaTeX macros and 4 tables in {out_dir}/")


if __name__ == "__main__":
    main()
