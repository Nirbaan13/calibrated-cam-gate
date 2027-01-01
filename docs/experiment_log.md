# Experiment Log — Calibrated Runtime Assurance for Learned CAMs

**Research Question (1 sentence):** Can a proposer-agnostic, conformally calibrated runtime assurance gate (with an independent physics check, bounded-iteration refiner, and pre-validated fallback) guarantee finite-sample collision-risk control for learned impulsive LEO collision-avoidance maneuvers under dynamics mismatch and thruster faults while meeting an onboard compute deadline?

**Started:** 2026-12-20

---

## Pre-Registered Hypotheses (written before running main experiments)

- **H1 (Nominal Risk Control):** In the calibration regime (`R0`), Conformal Risk Control (CRC) keeps empirical joint unsafe-acceptance risk $\le \alpha$ (on average across splits) and Learn-then-Test (LTT) keeps conditional unsafe-acceptance risk $\le \alpha$ with confidence $1 - \delta$, whereas naive gates ($\lambda = 0$ or uncalibrated) exceed $\alpha$.
- **H2 (Distribution Shift):** Under dynamics/perturbation shift (`R1`–`R5`), unadjusted `R0` calibration violates $\alpha$, while regime-specific (Mondrian) or covariate-shift weighted calibration restores risk control close to $\alpha$. Unseen regime `R6` is reported strictly as empirical robustness (no guarantee claimed).
- **H3 (Runtime + Efficiency):** Gate + deterministic-cap refiner + fallback matches cold-start recursive polynomial optimization on safe-maneuver success within the onboard deadline at p99, with modest $\Delta v$ regret.
- **H4 (Independent Check G1):** Independent physics propagation (`G1`) catches unsafe proposer failures that checking against the proposer's own predicted trajectory misses.

## Pre-Registered Ablations

1. Remove `G1` (independent propagation check)
2. Remove calibrated margin ($\lambda = 0$)
3. Remove refiner (Stage B)
4. Remove fallback (Stage F)
5. Swap proposer (`P1` NN, `P2` RL, `P3` cold-start recursive polynomial, `P4` analytic)

## Pivot / Stop Rules

- **Checkpoint 1 (Evaluator Gap):** At $\alpha = 0.01$, if the calibrated gate accepts $< 50\%$ of truly safe maneuvers, upgrade the cheap runtime evaluator $\hat{p}$ (or use a two-tier gate) before proceeding to Phase 3.
- **Checkpoint 2 (Proposer Value):** If the supervised NN proposer (`P1`) does not reduce refiner iterations or p99 latency by $\ge 30\%$ vs cold-start `P3`, report honestly and keep the proposer-agnostic framing.
- **Calibration Feasibility:** Require $n \ge 1/\alpha - 1$ per regime (target 2,000–5,000 calibration, 20,000+ test per cell).

---

## Dated Log

### 2026-12-20 — Phase 0–2 Baseline & Checkpoint 1
- Initialized repository layout (`sim/`, `evaluators/`, `proposers/`, `gate/`, `experiments/`, `tests/`, `results/`, `docs/`).
- Environment: Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, PyArrow 26.0.1, Pytest 9.2.0.
- All 14 unit tests (`T1`–`T10`) pass (two-body energy drift $< 10^{-9}$, DOP853 cross-check $< 1\text{ cm}$, $J_2$ drift within 1%, CW burn shift within 1%, 2D $P_c$ agrees with `dblquad` to $< 10^{-9}$ and Monte Carlo within $3\sigma$, CRC & LTT toy checks, bitwise reproducibility, split leakage, deadline harness).
- **Checkpoint 1 (`n_cal=300, n_test=300`, $\alpha = 0.01$):**
  - `kepler_cw` failed completely in LEO (`safe_acc = 0.000`, `res_med = +25.8` decades) due to $J_2$ omission.
  - `j2_drag_cw` (after fixing rotating-frame Coriolis Jacobian in CW covariance) achieved `safe_acc = 0.415` (no faults) / `0.167` (with faults) — below the 50% bar due to eccentric+$J_2$ covariance drift over 3–4 orbits.
  - Upgraded to `j2_stm` (**2.45 ms** runtime vs **11.5 ms** reference): achieved **`safe_acc = 96.7%`** (no faults, $\hat{\lambda}=0.28$) and **`78.7%`** (with faults, $\hat{\lambda}=2.05$, vs naive risk `0.0833`), **PASSING Checkpoint 1**.
  - Under full combined shift `R5`, naive risk jumps to `0.113–0.130` and `p99` residual reaches `+20` decades, confirming the need for shift-aware calibration and multi-stage fallback.
- Next: Phase 3 (ESA Kelvins statistics + scenario dataset Parquet pipeline), Phase 4 (P3 recursive polynomial/SQP refiner + P1 supervised MLP + P2 RL proposers — Checkpoint 2), and Phase 5 (full cascade calibration).

### 2026-12-22 — Phases 3, 4 (Checkpoint 2), and 5 (Cascade Calibration)
- **ESA Kelvins Dataset (`Zenodo 4463683`):** Downloaded and extracted empirical LEO quantiles across 162,634 CDMs / 13,154 events (12,991 LEO) into `experiments/configs/kelvins_stats.yaml`.
- **Phase 3 Dataset (`results/dataset_R0.parquet`):** Generated 3,800 scenarios (`train=1200, val=300, cal_A=500, cal_B=500, cal_F=300, test=1000`) in 23.4s on 4 workers; P3 convergence `97.34%` (mean `2.09` iters); `T9` leakage test PASSED.
- **Phase 4 / Checkpoint 2 (`val`, `n=200`, target `log10 Pc <= -4.5`):**
  - `P1_mlp_warm`: `55.0%` direct accept, `0.91` mean refiner iters (**−56.1% vs P3**, clearing the 30% Checkpoint 2 bar), `100.0%` success, `0.0234 m/s` mean $\Delta v$.
  - `P2_ppo_warm`: `95.5%` direct accept, `0.09` mean refiner iters (−95.7% vs P3), `4.59 ms` mean / `14.50 ms` p99 latency, `100.0%` success, `0.1429 m/s` mean $\Delta v$.
  - `P3_cold_poly`: `2.08` mean iters, `9.16 ms` mean / `15.74 ms` p99, `98.0%` success, `0.0204 m/s` mean $\Delta v$.
  - `P4_analytic`: `83.0%` success, `28.32 ms` mean, `0.0550 m/s` mean $\Delta v$.
- **Phase 5 Cascade Calibration (`R0`, `n_test=1000`, `p_miss=0.001`):**
  - **H1 confirmed:** Naive ($\lambda=0$) joint risk is `0.396` (P1), `0.016` (P2), `0.312` (P3), `0.078` (P4). Cascade-CRC ($\alpha_{\text{total}}=0.02$) controls joint risk to `0.013` (P1, `80.0%` delivered), `0.012` (P2, `99.9%` delivered), `0.006` (P3, `80.0%` delivered), and `0.011` (P4, `79.2%` delivered).
  - **CRC vs Residual-Quantile & DRO-CVaR:** Heavy-tailed log-$P_c$ residuals push Residual-Quantile (`15–17` decades) and DRO-CVaR (`17–19` decades) to extreme conservatism, whereas CRC calibrates the bounded binary unsafe loss directly (`lam=0.61` for P2 with `97.0%` Stage A accept and `0.008` risk; `lam=2.39` for P4 with `73.7%` accept).
  - **H4 confirmed:** Removing `G1` (using P1's own predicted risk) yields `0.527` unsafe-acceptance rate vs `0.013` with independent `G1` + Cascade-CRC.
  - **Mathematical finding:** Missed-burn probability $p_{\text{miss}}$ sets an irreducible floor on single-burn risk $\alpha$, and LTT at $K=61, \delta=0.1, \alpha=0.01$ requires $\ge 639$ accepted calibration points (hence `lam=inf` at $n_{\text{cal}}=500$, motivating $n_{\text{cal}} \ge 2,000$ in Phase 6).
- Next: Phase 6 (full `R0`–`R6` distribution shift + Mondrian/weighted CRC + out-of-envelope fault matrix) & Phase 7 (ARM64 latency benchmark).

### 2026-12-22 — Phases 6, 7, 8 & 3D Monte Carlo Validation
- **2D vs 3D Linear Monte Carlo Validation (`experiments/validate_3d_mc.py`, `n=30`, 300k draws each):** `29/30 (96.7%)` within $3\sigma$, median $|z| = 0.51$.
- **Phase 6 Regime Shift Matrix (`R0`–`R6`, 7,000 scenarios, `alpha=0.01`, `n_test=500`):**
  - **H2 confirmed:** Unadjusted `R0`-CRC degrades under perturbation shift (`R1: 0.018`, `R3: 0.026`, `R4: 0.042`, `R5: 0.028`). Mondrian CRC restores risk control (`R1: 0.006` @ `95.2%` accept, `R5: 0.006` @ `89.2%` accept). Held-out `R6` (diurnal-bulge atmosphere, never enters calibration) achieves `0.020` unadjusted / `0.014` weighted (reported strictly as empirical robustness).
- **Phase 6 Fault Sweeps (26 stress points, `n_test=300`):**
  - Asymmetric thrust-scale sensitivity (`14.3%` unsafe at `0.3x` out-of-envelope vs `0%` at `1.2x–1.5x`).
  - Pointing error robust inside envelope (`<= 0.67%` up to `10 deg`).
  - Covariance mis-scaling is the dominant risk driver (`0%` at `1x` -> `15.3%` at `3x` -> `22.0%` at `5x`).
  - Missed-burn probability tracks the linear irreducible risk floor (`0%` -> `11.0%` at `p_miss=0.10`).
- **Phase 7 End-to-End Runtime Latency (`x86_64`, `n=150`):**
  - `P2_ppo`: **`6.28 ms` mean / `8.29 ms` p95 / `26.10 ms` p99** (`0.67%` misses at 50 ms; **9.2× faster** than cold-start `P3_poly`).
  - `P3_poly`: `58.00 ms` mean / `97.93 ms` p99 (`66.7%` misses at 50 ms).
  - `P4_analytic`: `40.22 ms` mean / `102.08 ms` p99 (`25.3%` misses at 50 ms).
  - `P1_mlp`: `52.39 ms` mean / `86.85 ms` p99 (high Stage B fallback rate because P1 was trained on `-4.5` targets; retraining P1 on `-6.5` targets is a straightforward next improvement).
- **Phase 8 Figures (`experiments/make_figures.py`):** Rendered `fig1`–`fig5` directly from cached Parquet/NPZ files into `results/figures/`.
- **Next (Optional Cloud Scale-Up & Manuscript):** Scale `n_cal` to 2,000–5,000 and `n_test` to 20,000 on a GCP high-CPU VM, run Phase 7 on an ARM64 (`t2a` or Raspberry Pi) target, and draft the arXiv preprint.

### 2026-12-22 — GCP Scale-Up (`353,500` Scenarios) & ARM64 (`t2a`) Hardware Benchmark
- **ARM64 Hardware (`t2a-standard-2` Ampere Altra, single-threaded PyTorch, `n=200`):**
  - `P1_mlp` (retrained `-6.5`): `8.33 ms` mean / `40.10 ms` p95 / `56.23 ms` p99 (`89.5%` Stage A accept, `2.0%` misses @ 50 ms, `0.0%` @ 100 ms; **6.0× faster** than `P3_poly`).
  - `P2_ppo`: `6.02 ms` mean / `6.83 ms` p95 / `52.46 ms` p99 (`96.0%` Stage A accept, `1.5%` misses @ 50 ms, `0.0%` @ 100 ms; **8.3× faster** than `P3_poly`).
  - `P3_poly`: `49.82 ms` mean / `80.41 ms` p99 (`51.5%` misses @ 50 ms).
  - `P4_analytic`: `27.13 ms` mean / `89.01 ms` p99 (`13.0%` misses @ 50 ms).
- **GCP Scale-Up (`c2d-highcpu-16`, `n_test=20,000` per regime across `R0`–`R6`, `p_miss=2e-4`):**
  - `P2_ppo` (`n_cal=7,500`, 192,500 scenarios):
    - $\alpha = 0.01$: LTT ($\delta=0.05, K=41$) certifies cleanly on `R0` (`cond_risk=0.00764`, 95% upper `0.00876 < 0.01`, `96.2%` accept), `R1` (`0.00478`, `95.2%` accept), and `R4` (`0.00821`, 95% upper `0.00944 < 0.01`, `85.9%` accept). Mondrian CRC restores `R5` (`0.00780` vs unadjusted `0.02180`, `88.4%` accept).
    - $\alpha = 10^{-3}$: CRC achieves `joint_risk=0.00075` (`91.1%` accept) in `R0` and `0.00040` (95% upper `0.00072 < 0.001`, `82.0%` accept) in `R1`, whereas unadjusted `R0`-CRC fails 11× under `R4`/`R5` shift (`0.0110–0.0117`).
  - Both GCP VMs (`cam-gate-arm64`, `cam-gate-scaleup`) deleted immediately after GCS download.

### 2026-12-23 — Phase 3: Stronger Science (Pilot, Validations & Theoretical Audit)
- **Non-Monotonic Conformal Literature Audit (`arXiv:2604.01502v3`, `2602.20151v1`, `2603.02196v4`):**
  - Total executed risk $L_{\text{total}}$ (including escalations `E`) is non-monotonic in $(\lambda_A, \lambda_B, \lambda_F)$ and has a non-zero endpoint $\mathbb{E}[u_E] \ge p_{\text{miss}} \approx 0.01$ under `locked_spec`.
  - `2604.01502` (Aldirawi, Li, Guo, 2026): requires population-safe endpoint $R(\lambda_m) \le \alpha - D(m,n)$ with $D(m,n) = \mathcal{O}(\sqrt{\log m / n})$; violated for `locked_spec` at $\alpha \le 0.01$ and vacuous at $n_{\text{cal}} \le 3000$.
  - `2602.20151` (Angelopoulos, 2026): Prop. 2 requires $\ell(\cdot;1)=0$ a.s. (violated by missed burns); Prop. 3 requires Lipschitz loss (violated by 0–1 threshold); Prop. 4–5 address 1D selective risk via bootstrap stability, not total cascade risk.
  - `2603.02196` (Prinster et al., ICML 2026): requires known safe stochastic reference policy $\pi_0$ ($\mathbb{E}[\ell] \le \alpha$), closed-form policy likelihood ratios $\pi_t/\pi_0$, and stationary contexts — none hold for deterministic CAM proposers under `locked_spec` and force-model shift `R1`–`R6`.
- **Orekit 13.1 Propagator Validation (`experiments/validate_propagator_orekit.py`, 50 LEO orbits, 1–12 h):**
  - `two_body`: pos err med `0.0071 m`, p95 `0.0198 m`, max `0.0297 m`.
  - `j2`: pos err med `0.0071 m`, p95 `0.0199 m`, max `0.0299 m`.
  - `j2_j3_j4_c22` (rotating Earth frame): pos err med `0.0071 m`, p95 `0.0199 m`, max `0.0299 m`.
  - `j2_drag_500km`: pos err med `0.0075 m`, p95 `0.6707 m`, max `3.1141 m`.
- **2D vs 3D Linear Monte Carlo Validation (`experiments/validate_3d_mc.py`, 1,050 cases, 200k draws/case):**
  - `nominal_kelvins` (`n=800`): `99.9%` consistent within $3\sigma$ of null binomial SE (`med |z|=0.42`, `p95 |z|=1.82`).
  - `low_vrel (<1 km/s)` (`n=250`): `100.0%` consistent within $3\sigma$ (`med |z|=0.49`, `p95 |z|=1.95`); `low_vrel (<0.2 km/s)` (`n=121`): `100.0%` consistent (`med |z|=0.53`, `p95 |z|=2.06`).
  - Scope boundary noted: rectilinear 3D MC validates velocity-uncertainty projection down to 50 m/s, not curved-trajectory long encounters ($v_{\text{rel}} \lesssim 10$ m/s).
- **Phase 3 Pilot (`experiments/run_phase3_science.py`, `locked_spec`, 20 calibration seeds, 138.1 s on 4 vCPUs):**
  - Part A (`n_base_pool=600`, 50/50 cal/test over 20 seeds):
    - Fixed-target `P3_poly`: `1e-5` -> `0.4330` risk (`0.0220 m/s`), `1e-6` -> `0.3642` (`0.0294 m/s`), `1e-7` -> `0.3185` (`0.0360 m/s`), `1e-8` -> `0.2570` (`0.0420 m/s`).
    - Chance-constrained `RobustCAM`: `alpha=0.01` -> `0.1122` risk (`0.0523 m/s`), `alpha=0.05` -> `0.1290` (`0.0488 m/s`).
    - `SingleStage_CRC (alpha=0.01)`: gated `0.0088`, total `0.0132`, esc `78.2%`, dv `0.7866 m/s`.
    - `Cascade3_CRC (alpha=0.01)`: gated `0.0022`, total `0.0065`, esc `93.5%`, dv `0.9363 m/s`.
    - `Cascade3_CRC (alpha=0.02)`: gated `0.0070`, total `0.0113`, esc `78.8%`, dv `0.7920 m/s` (matches `SingleStage_CRC (alpha=0.01)` at ~0.012 total risk & ~0.79 m/s dv).
    - **Reported failure / diagnosis:** Under `locked_spec` with `n_cal=300`, naive 3-stage budget splitting (`0.45/0.35/0.20`) yields $\alpha_F = 0.002 < 1/(n_{\text{cal}}+1)$, forcing $\lambda_F = +\infty$ and higher escalation than single-stage CRC.
  - Part B (`n_shift=250/regime`, `R0`–`R6`, 20 seeds):
    - Onboard 1-orbit J2-vs-GNSS OD residual detector (5 m GNSS noise, zero oracle regime label): `AUROC=0.988–0.989` on severe drag/storm shifts `R4`/`R5`/`R6` (`flag@95% = 95.2–97.6%`), vs `0.49–0.55` on subtle `R1`/`R2`/`R3` (below 5 m GNSS noise over 1 orbit — reported honestly).
    - `Onboard_Shift_Adaptive` cuts `R5` gated risk `0.0092 -> 0.0008` and `R6` gated risk `0.0156 -> 0.0024` (total `0.0288 -> 0.0156`) while preserving `R0` acceptance (`23.0%` vs `23.5%` oracle).
    - `Weighted_CDM_Only` and `Weighted_Onboard_OD` suffer high density-ratio variance at `n_cal=125`, collapsing acceptance to `0–1.9%` (reported honestly).
- **Phase 3 Full-Scale GCP Run (`c2d-highcpu-16`, `us-central1-a`, 68,000 scenarios, 8.2 min total, ~\$0.08 compute cost, VM deleted immediately):**
  - Saved to `results/phase3_full/phase3_summary_{locked_spec,narrow_sensitivity_pmiss_0.001}.json` & `.parquet` (`n_base_pool=6,000` -> `n_cal=3,000/n_test=3,000`; `n_shift=4,000/regime` -> `n_cal=2,000/n_test=2,000`; 20 calibration seeds each).
  - **`locked_spec` Part A (20 seeds, 90% `[p05, p95]`):**
    - `FixedTarget_1e-5..1e-8`: total risk `0.4063 -> 0.2425` (`dv = 0.0207 -> 0.0387 m/s`).
    - `RobustCAM (alpha=0.01)`: total risk `0.1063 [0.1018, 0.1117]` (`dv = 0.0503 m/s`).
    - `SingleStage_CRC (alpha=0.01/0.02/0.05)`: total risk `0.0155 / 0.0251 / 0.0550`, `dv = 0.7609 / 0.7166 / 0.6172 m/s`.
    - `Cascade3_CRC (alpha=0.01/0.02/0.05)`: total risk `0.0107 / 0.0170 / 0.0349`, `esc = 79.1% / 75.6% / 21.9%`, `dv = 0.7956 / 0.7612 / 0.3612 m/s`. At $\alpha = 0.05$, 3-stage cascade achieves both 36% lower total risk (`0.0349` vs `0.0550`) and 41% lower $\Delta v$ (`0.3612` vs `0.6172 m/s`) than single-stage CRC.
  - **`narrow_sensitivity_pmiss_0.001` Part A (labelled sensitivity case, 20 seeds):**
    - `FixedTarget_1e-5..1e-8`: total risk `0.2801 -> 0.0885`; `RobustCAM (alpha=0.01)`: `0.1645`.
    - `SingleStage_CRC (alpha=0.01/0.05)`: total risk `0.0104 / 0.0502`, `dv = 0.6628 / 0.3959 m/s`.
    - `Cascade3_CRC (alpha=0.01/0.05)`: total risk `0.0080 / 0.0356`, `esc = 11.8% / 1.1%`, `dv = 0.2780 / 0.1591 m/s` (**2.38×–2.49× lower $\Delta v$ at lower total risk** than single-stage CRC).
  - **Part B Onboard Shift Indicators (`n_cal=2,000, n_test=2,000/regime`, 20 seeds, $\alpha=0.02$):**
    - Detector AUROC (zero oracle regime label): `R4=0.979`, `R5=0.978`, `R6=0.977` (`flag@95% = 94.0–94.8%`), vs `R1–R3 = 0.509–0.527` (below 5 m GNSS noise over 1 orbit).
    - `locked_spec`: `Onboard_Shift_Adaptive` matches `Oracle_Mondrian_CRC` on `R0` (`0.0194` vs `0.0195`, `acc=29.7%`), and on `R5`/`R6` cuts gated risk from `0.0287 -> 0.0175` and `0.0267 -> 0.0144` where `Weighted_CDM_Only` fails (`0.0281`, `0.0263`). `Weighted_Onboard_OD` collapses to `0.0%` accept on `R5`/`R6` due to support mismatch (reported honestly).
- **Unified-Cascade Phase 5 & Phase 7 Re-run (`locked_spec`, loaded lambdas from `results/calibrated_lambdas_locked_spec.json`):**
  - Phase 5 (`R0`, `n_test=1000`): `P1_mlp` `total_exec_risk=0.0320` (`mean_dv=0.4482`), `P2_ppo` `0.0160` (`0.4940`), `P3_poly` `0.0240` (`0.4692`), `P4_analytic` `0.0160` (`0.4940`).
  - Phase 7 (`x86_64`, `n=150`, loaded `locked_spec` lambdas): `P1_mlp` (`lam_A=5.15`) `mean=32.30 ms, p95=61.26 ms, p99=66.88 ms, acc_A=35.3%, miss@50ms=24.7%`; `P2_ppo` (`lam_A=inf`) `mean=40.54 ms, p99=60.40 ms`; `P3_poly` (`lam_A=2.93`) `mean=38.22 ms, p99=82.52 ms, miss@50ms=46.0%`; `P4_analytic` (`lam_A=inf`) `mean=60.22 ms, p99=89.75 ms, miss@50ms=78.0%`.



## 2026-12-24 — ARM64 Locked-Spec Hardware Benchmark & Acta Astronautica (`elsarticle`) PDF

- **ARM64 Benchmark (`scripts/bench_arm64.py`, GCP `t2a-standard-2`, 2-core `aarch64`, $n=200$, loading `results/calibrated_lambdas_locked_spec.json`):**
  - `P1_mlp` ($\hat{\lambda}_A=5.15$): mean `22.62 ms`, p95 `42.93 ms`, p99 `51.78 ms`, max `52.82 ms`, Stage A acc `31.5%`, miss@50ms `1.5%`, miss@100ms `0.0%`.
  - `P2_ppo` ($\hat{\lambda}_A=\infty$): mean `27.61 ms`, p95 `40.17 ms`, p99 `48.50 ms`, max `53.12 ms`, Stage A acc `0.0%`, miss@50ms `0.5%`, miss@100ms `0.0%`.
  - `P3_poly` ($\hat{\lambda}_A=2.93$): mean `27.68 ms`, p95 `51.50 ms`, p99 `57.13 ms`, max `58.23 ms`, Stage A acc `27.5%`, miss@50ms `7.0%`, miss@100ms `0.0%`.
  - `P4_analytic` ($\hat{\lambda}_A=\infty$): mean `38.85 ms`, p95 `55.68 ms`, p99 `64.26 ms`, max `66.73 ms`, Stage A acc `0.0%`, miss@50ms `20.0%`, miss@100ms `0.0%`.
  - Saved summary to `results/hardware/latency_summary_arm64_locked_spec.json` (and `.parquet`); deleted `cam-gate-arm64` VM (`Listed 0 items`).
- **Elsevier `elsarticle` Conversion & PDF Build:**
  - Converted `paper/main.tex` to `\documentclass[preprint,12pt]{elsarticle}`, `\journal{Acta Astronautica}`, `\bibliographystyle{elsarticle-num}`.
  - Updated `paper/generate_paper_macros.py` to emit 71 macros (including ARM64) and `\resizebox{\textwidth}{!}{...}`-wrapped tables (zero table overflow).
  - Compiled `paper/main.pdf` (17 pages, zero LaTeX/BibTeX errors, zero undefined citations/references).

## 2026-12-24 — Post-Audit Engineering Fixes (Pre-Run Log)

Following an independent 6-point technical audit, we identified four genuine defects in our previous runs (old results preserved in `results/phase3_full/` and `docs/experiment_log.md` above):
1. **Causal leak in `gate/shift_monitor.py`:** `extract_onboard_shift_features()` propagated forward `+5400 s` from burn epoch `t0` instead of back-propagating `-5400 s` to observe the preceding orbit `[t0 - 5400s, t0]`. **Fix:** Strictly back-propagate `-obs_horizon_s` under `scenario.force_model_p`, then propagate forward `+obs_horizon_s` under onboard nominal `J2` and compare to GNSS-noisy `scenario.state_p_t0`. Add unit test `T17` verifying causality.
2. **Naive nominal-only sizing and blunt `1.0 m/s` escalation:** Because Stages A/B/F targeted nominal `-6.5/-7.0` with `cov_scale=1.0` and Stage E blindly fired `dv_max = 1.0 m/s`, the cascade escalated 22%–79% of cases and lost to a blind fixed `+T` burn (`0.36 m/s` achieved `1.23%` risk vs. Cascade-CRC `3.49%` at `0.361 m/s`). **Fix (without changing the locked fault envelope, regimes, $\alpha$, or splits):**
   - Use declared-envelope onboard covariance inflation (`cov_scale = 1.5`, `dv_shrink = 0.85`) inside `G1`, Stage B refiner (`target=-18.0`), Stage F tangential fallback (`target=-22.0`), and Stage E safe escalation (`target=-28.0`, capped at `dv_max=1.0`).
   - Retrain `P1_mlp` on fault-aware 3D minimum-norm targets (`R15` under `cov_scale=1.5`, `dv_shrink=0.85`) using only `SEED_BLOCKS["train"]`.
3. **Table 2 & baseline fairness:** Add Fixed `+T` burns (`0.10, 0.20, 0.36, 0.60, 1.00 m/s`) as mandatory baselines in `run_phase3_science.py` and report ALL three $\alpha \in \{0.01, 0.02, 0.05\}$ in Table 2 and Figure 2.
4. **Table 4 distribution alignment & branch transparency:** Run Phase 5 (`run_phase5_cascade.py`) and Phase 7 (`run_phase7_latency.py`) on the exact same Kelvins scenario generator (not legacy `data/dataset_R0.parquet`) and report exact Stage A acceptance rates alongside risk and latency.

### Post-Audit v2 Full-Scale Results (`c2d-highcpu-16` + `t2a-standard-2`, both VMs deleted)
- **Phase 3 Part A (`locked_spec`, 6,000 pool, 20 seeds):**
  - `FixedPlusT_0.36`: total risk `0.0123 [0.0103, 0.0140]`, `dv = 0.3600 m/s`
  - `Cascade3_CRC_a0.01`: total risk `0.0118 [0.0080, 0.0138]`, `dv = 0.1673 m/s` (**2.15× less fuel** than Fixed `+T` `0.36 m/s` at lower risk), `acc_A = 21.6%`
  - `Cascade3_CRC_a0.02`: total risk `0.0153 [0.0106, 0.0191]`, `dv = 0.1553 m/s`, `acc_A = 40.7%`
  - `Cascade3_CRC_a0.05`: total risk `0.0264 [0.0216, 0.0327]`, `dv = 0.1174 m/s` (**41% less fuel** than Fixed `+T` `0.20 m/s` at lower risk `0.0264` vs `0.0370`), `acc_A = 89.7%`
- **Phase 3 Part A (`narrow_sensitivity`, $p_{\mathrm{miss}}=0.001$, 20 seeds):**
  - `Cascade3_CRC_a0.01`: total risk `0.0050`, `dv = 0.1134 m/s`, `acc_A = 99.4%` (**43% less fuel** and 2.4× lower risk than Fixed `+T` `0.20 m/s`).
- **Phase 3 Part B (Causal 1-orbit lookback `[t0 - 5400s, t0]`, 4,000/regime, 20 seeds):**
  - AUROC: `R4 = 0.975`, `R5 = 0.976` (`94.0%` flagged at 95% threshold), `R6 = 0.976`; subtle shifts `R1–R3 = 0.504–0.536`.
- **Phase 5 & Phase 7 Unified Kelvins Cascade (`n_cal=1500, n_test=1500`; latency `n=200` on $x86\_64$ and ARM64):**
  - All 4 proposers calibrate to finite $\hat{\lambda}_A$ (`P1=17.97`, `P2=7.95`, `P3=16.69`, `P4=16.77`) with active Stage A acceptance (`36.1%`, `67.8%`, `39.3%`, `42.5%`).
  - `P2_ppo` achieves lowest latency (`16.16 ms` mean / `3.39 ms` median $x86\_64$; `29.45 ms` mean / `5.97 ms` median ARM64); `P1_mlp` & `P3_poly` achieve lower $\Delta v$ (`0.1623` & `0.1545 m/s`).

## 2027-01-01 — Reviewer-Preemption Ablations (Bucket 2, Pre-Run Log)

Without altering the locked fault envelope, regimes, $\alpha$, or splits, we add three reviewer-preemption items:
1. **Uncalibrated fault-aware ablation in Phase 3 Part A (`experiments/run_phase3_science.py`):** Add `FaultAware_P1_NoGate` (Stage A `P1_mlp` executed directly without conformal gate $G_2$) and `FaultAware_Refiner_NoGate` (Stage B fault-aware 3D refiner without $G_2$) to isolate the exact risk-control contribution of conformal gating $G_2$ on top of fault-aware sizing.
2. **95% nominal alarm threshold in Phase 3 Part B (`experiments/run_phase3_science.py`):** Add `Onboard_Shift_Adaptive_95` (95% Mahalanobis threshold, flagging ~94% of storms at ~5% nominal false-alarm rate) alongside `Onboard_Shift_Adaptive` (99% threshold) to evaluate the nominal-acceptance vs. storm-risk-restoration tradeoff directly.
3. **System architecture block diagram (`fig0_rta_architecture.png`):** Add a clean visual schematic of the 3-stage RTA cascade and causal 1-orbit GNSS-vs-$J_2$ shift monitor in Section 3 of `paper/main.tex`.

### Bucket 2 Reviewer-Preemption Results (`cam-gate-b2` deleted, `Listed 0 items`)
- **Uncalibrated fault-aware ablations (`locked_spec`, 20 seeds):**
  - `FaultAware_P1_NoGate`: total risk `0.0322 [0.0296, 0.0360]`, `dv = 0.1133 m/s` (violates $\alpha=0.01$ and $\alpha=0.02$; adding $G_2$ cuts risk to `0.0118` and `0.0153`).
  - `FaultAware_Refiner_NoGate`: total risk `0.0181 [0.0153, 0.0204]`, `dv = 0.1356 m/s` (still violates $\alpha=0.01$).
- **Causal 95% vs. 99% shift-alarm threshold (`locked_spec`, $\alpha=0.02$, 20 seeds):**
  - `R0`: `Onboard_Shift_Adaptive_95` achieves `72.7%` acceptance (vs. `76.6%` Oracle Mondrian) and `0.0188` gated risk.
  - `R5` (storm): gated risk drops from `0.0588` (unadjusted) and `0.0330` (99%) to **`0.0042 [0.0025, 0.0056]`** (total risk `0.0449`, lower than Oracle Mondrian `0.0464`).
  - `R6*` (held-out diurnal bulge): gated risk drops from `0.0586` (unadjusted) and `0.0318` (99%) to **`0.0028 [0.0015, 0.0040]`**.
- **Architecture diagram:** Added `fig0_rta_architecture.png` in Section 3 of `paper/main.tex` and recompiled `paper/main.pdf`.
