# Declared Fault Envelope & Perturbation Regimes

Locked prior to running main experiments (2026-12-20).

## 1. Orbit & Encounter Scope

- **Regime:** Low Earth Orbit (LEO), altitude $h \in [400, 800]\text{ km}$, near-circular ($e \in [0, 0.02]$).
- **Encounter type:** Single short-term encounter, relative speed $v_{\text{rel}} \ge 1\text{ km/s}$ (typically $5$–$15\text{ km/s}$).
- **Maneuver:** Single impulsive burn $\Delta v \in \mathbb{R}^3$ applied at burn time $t_m < t_{\text{TCA}}$ (lead time $0.5$ to $10$ orbits before TCA).
- **Thruster limit:** $\|\Delta v\|_2 \le \Delta v_{\max}$ (default $\Delta v_{\max} = 1.0\text{ m/s}$ for routine LEO CAMs).
- **Collision probability thresholds ($p_{\text{lim}}$):**
  - Primary: $p_{\text{lim}} = 10^{-4}$ ($\log_{10} p_{\text{lim}} = -4.0$)
  - Stress levels: $10^{-5}$ and $10^{-6}$
- **Target risk levels ($\alpha$):** Primary $\alpha = 10^{-2}$ and $10^{-3}$.

## 2. Perturbation Regimes (`R0`–`R6`)

| Regime ID | Description | Enters Calibration? |
|---|---|---|
| `R0` | Two-body + $J_2$ + nominal exponential-atmosphere drag | Yes (training & nominal calibration) |
| `R1` | High solar activity: atmospheric density multiplier $\in [1.5, 3.0]$ | Mondrian / weighted shift study |
| `R2` | Drag-coefficient / ballistic-coefficient error: $B_C$ multiplier $\in [0.6, 1.8]$ | Mondrian / weighted shift study |
| `R3` | Solar radiation pressure (SRP) enabled ($C_R \in [1.0, 1.8]$, $A/m \in [0.005, 0.03]\text{ m}^2/\text{kg}$) | Mondrian / weighted shift study |
| `R4` | Higher-order zonal/tesseral gravity field ($J_2, J_3, J_4$ + zonal/tesseral terms) | Mondrian / weighted shift study |
| `R5` | Combined shift (`R1` + `R2` + `R3` + `R4`) | Mondrian / weighted shift study |
| `R6` | Held-out family never used in calibration (piecewise-tabulated / Harris-Priester-style diurnal bulge atmosphere model) | **Never** (empirical robustness only) |

## 3. Execution Fault Envelope ($\omega$)

Executed burn model:
$$\Delta v_{\text{exec}} = \mathbb{I}(\text{not missed}) \cdot (1 + \varepsilon_m) \, R(\varepsilon_\theta) \, \Delta v \quad \text{applied at } t_m + \tau$$
Combined with covariance mis-scaling factor $s_{\text{cov}}$ on the true covariance matrix at TCA.

| Fault Parameter | Declared In-Envelope Range | Out-of-Envelope Stress Tests |
|---|---|---|
| Thrust magnitude scale $(1 + \varepsilon_m)$ | $[0.5, 1.2]$ (nominal calibration: $\text{TruncNorm}$ or $\text{Uniform}$ in envelope) | $[0.2, 0.5)$ and $(1.2, 1.5]$ |
| Pointing error $\|\varepsilon_\theta\|$ | $[0^\circ, 10^\circ]$ (typical $[1^\circ, 10^\circ]$) | $(10^\circ, 25^\circ]$ |
| Burn timing delay $\tau$ | $[0, 180]\text{ s}$ (0 to 3 minutes) | $(180, 600]\text{ s}$ |
| Missed burn probability $p_{\text{miss}}$ | $0.01$ (1%, declared) — also sweep $0.00$ to $0.05$ | $0.10, 0.20$ |
| Covariance mis-scaling $s_{\text{cov}}$ (std scale) | $[0.5, 3.0]$ | $(3.0, 5.0]$ |

> **Scope of Guarantee:** Under exchangeability between calibration and deployment draws $(s, \omega)$, the conformal guarantee bounds accepted-and-unsafe maneuvers *inside* the declared fault envelope and calibration regime, as judged by the reference evaluator $P_c^*$. Faults outside the envelope and regime `R6` are strictly empirical stress tests.
