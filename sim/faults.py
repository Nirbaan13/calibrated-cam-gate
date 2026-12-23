"""Execution-fault model (omega) for impulsive collision-avoidance maneuvers.

The default `locked_fault_envelope()` matches `docs/fault_and_regime_spec.md` verbatim.
Any alternative envelope (such as `narrow_sensitivity_envelope()`) must be explicitly
labelled as a sensitivity study and logged in `docs/experiment_log.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FaultEnvelope:
    """Declared in-envelope fault distribution parameters (defaults match locked spec)."""

    name: str = "locked_spec"
    scale_min: float = 0.5
    scale_max: float = 1.2
    pointing_deg_min: float = 1.0
    pointing_deg_max: float = 10.0
    delay_s_min: float = 0.0
    delay_s_max: float = 180.0
    missed_burn_prob: float = 0.01
    cov_scale_min: float = 0.5
    cov_scale_max: float = 3.0


def locked_fault_envelope() -> FaultEnvelope:
    """Return the locked fault envelope from docs/fault_and_regime_spec.md."""
    return FaultEnvelope(
        name="locked_spec",
        scale_min=0.5,
        scale_max=1.2,
        pointing_deg_min=1.0,
        pointing_deg_max=10.0,
        delay_s_min=0.0,
        delay_s_max=180.0,
        missed_burn_prob=0.01,
        cov_scale_min=0.5,
        cov_scale_max=3.0,
    )


def narrow_sensitivity_envelope(missed_burn_prob: float = 0.001) -> FaultEnvelope:
    """Labelled narrow sensitivity envelope (NOT the primary locked spec)."""
    return FaultEnvelope(
        name=f"narrow_sensitivity_pmiss_{missed_burn_prob:g}",
        scale_min=0.85,
        scale_max=1.15,
        pointing_deg_min=0.5,
        pointing_deg_max=5.0,
        delay_s_min=0.0,
        delay_s_max=60.0,
        missed_burn_prob=missed_burn_prob,
        cov_scale_min=0.7,
        cov_scale_max=1.8,
    )


@dataclass(frozen=True)
class FaultDraw:
    """Single realization of execution randomness omega."""

    missed_burn: bool
    thrust_scale: float
    pointing_rad: float
    pointing_axis: np.ndarray
    delay_s: float
    cov_scale: float

    @classmethod
    def zero(cls) -> "FaultDraw":
        return cls(
            missed_burn=False,
            thrust_scale=1.0,
            pointing_rad=0.0,
            pointing_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            delay_s=0.0,
            cov_scale=1.0,
        )


def sample_fault(envelope: FaultEnvelope, rng: np.random.Generator) -> FaultDraw:
    """Draw a fresh execution-fault realization omega from `envelope`."""
    missed = bool(rng.random() < envelope.missed_burn_prob)
    thrust_scale = float(rng.uniform(envelope.scale_min, envelope.scale_max))
    pointing_deg = float(rng.uniform(envelope.pointing_deg_min, envelope.pointing_deg_max))
    axis = rng.standard_normal(3)
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
    delay_s = float(rng.uniform(envelope.delay_s_min, envelope.delay_s_max))
    # Log-uniform covariance scale so 0.5x and 2x are balanced around 1x
    log_c = float(rng.uniform(np.log(envelope.cov_scale_min), np.log(envelope.cov_scale_max)))
    cov_scale = float(np.exp(log_c))
    return FaultDraw(
        missed_burn=missed,
        thrust_scale=thrust_scale,
        pointing_rad=float(np.deg2rad(pointing_deg)),
        pointing_axis=axis.astype(np.float64),
        delay_s=delay_s,
        cov_scale=cov_scale,
    )


def apply_fault_to_dv(dv: np.ndarray, fault: FaultDraw) -> np.ndarray:
    """Compute executed burn dv_exec = (1 + eps_m) * R(eps_theta) * dv (or 0 if missed)."""
    dv = np.asarray(dv, dtype=np.float64)
    if fault.missed_burn or float(np.linalg.norm(dv)) == 0.0:
        return np.zeros(3, dtype=np.float64)

    theta = fault.pointing_rad
    if theta == 0.0:
        dv_rot = dv
    else:
        # Rodrigues' rotation formula
        k = fault.pointing_axis
        ct = np.cos(theta)
        st = np.sin(theta)
        dv_rot = dv * ct + np.cross(k, dv) * st + k * np.dot(k, dv) * (1.0 - ct)

    return fault.thrust_scale * dv_rot
