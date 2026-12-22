# Calibrated Runtime Assurance for Learned Collision-Avoidance Maneuvers

Code and experiments for finite-sample runtime assurance of learned impulsive collision-avoidance maneuvers (CAMs) in Low Earth Orbit (400–800 km) under dynamics mismatch and thruster execution faults.

## Overview

The pipeline wraps any maneuver proposer (supervised neural network, RL policy, optimization solver, or analytic maneuver) inside a three-stage runtime assurance cascade:

1. **Stage A (Proposer + Gate):** Sanity checks (`G0`), independent orbital propagation (`G1`, $J_2$ + nominal exponential drag + STM covariance + 2D encounter-plane $P_c$), and a conformally calibrated acceptance gate (`G2`: accept iff $\hat{p}(s, \Delta v) + \lambda_A \le \log_{10} p_{\text{lim}}$).
2. **Stage B (Bounded-Iteration Refiner):** Deterministic-cap sequential minimum-norm B-plane refiner warm-started from the proposer candidate, gated with $\lambda_B$.
3. **Stage F (Fallback & Escalate):** Pre-validated tangential maneuver family gated with $\lambda_F$; if rejected, executes the largest allowed risk-reducing burn and flags for ground intervention.

Each stage threshold $(\lambda_A, \lambda_B, \lambda_F)$ is calibrated on a disjoint split (cascade calibration) using Conformal Risk Control (joint risk) or Learn-then-Test (high-confidence conditional risk).

## Repository Layout

```text
sim/          Orbital propagators (two-body, J2, J3/J4/C22/S22, drag, SRP, diurnal atmo),
              STM & CW covariance propagation, thruster fault model, LEO scenario generator
evaluators/   Encounter-plane 2D Pc (1D Gauss-Legendre + dblquad + 2D/3D MC),
              reference Pc* evaluator, fast onboard runtime evaluator
proposers/    P1 supervised MLP, P2 PPO/CMDP policy, P3 recursive-polynomial/sequential
              minimum-norm optimizer & refiner, P4 analytic tangential baseline
gate/         G0 sanity check, G1 independent check, CRC / weighted CRC / LTT / CVaR
              calibrators, cascade runtime pipeline
experiments/  Dataset generation, proposer training, cascade & regime-shift matrices,
              fault sweeps, 3D MC validation, latency benchmarks, figure generation
tests/        Unit and statistical verification suite (T1-T10)
docs/         Experiment log, literature notes, fault & regime specification
```

## Quickstart

```bash
# Install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy numba pandas pyarrow matplotlib pytest pyyaml sgp4
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

# Run verification suite (energy conservation, J2 drift, CW burn shift, 2D Pc vs MC, CRC/LTT toy checks, leakage, deadline)
PYTHONPATH=. .venv/bin/pytest
```

## Reproducing Experiments

```bash
# 1. Evaluator gap check (kepler_cw vs j2_drag_cw vs j2_stm)
PYTHONPATH=. .venv/bin/python experiments/run_checkpoint1.py

# 2. Build event-grouped LEO dataset & verify zero split leakage
PYTHONPATH=. .venv/bin/python experiments/build_dataset.py

# 3. Train P1 (MLP) and P2 (PPO) proposers and benchmark against P3/P4
PYTHONPATH=. .venv/bin/python experiments/train_and_checkpoint2.py

# 4. Run cascade calibration (CRC, LTT, DRO-CVaR, Residual-Quantile, Naive, No-G1)
PYTHONPATH=. .venv/bin/python experiments/run_phase5_cascade.py

# 5. Run R0-R6 distribution-shift matrix, fault sweeps, 3D MC check, and latency benchmarks
PYTHONPATH=. .venv/bin/python experiments/run_phase6_shift_and_faults.py
PYTHONPATH=. .venv/bin/python experiments/validate_3d_mc.py
PYTHONPATH=. .venv/bin/python experiments/run_phase7_latency.py

# 6. Regenerate all figures from cached Parquet/NPZ outputs
PYTHONPATH=. .venv/bin/python experiments/make_figures.py
```
