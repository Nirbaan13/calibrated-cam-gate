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
