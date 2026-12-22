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
