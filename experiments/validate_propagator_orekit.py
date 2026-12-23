"""Validate sim/propagators.py reference propagator against Orekit 13.1 NumericalPropagator.

Compares position and velocity residuals over 50 LEO orbits (horizons 1-12 h) across:
  - two_body: central gravity only
  - j2: two-body + J2 zonal harmonic
  - j2_j3_j4_c22: two-body + J2 + J3 + J4 + C22/S22 in rotating Earth frame
  - j2_drag: two-body + J2 + exponential drag (matched reference altitude/scale height)

Saves detailed per-orbit residuals to results/validation_propagator_orekit.parquet
and summary statistics to results/validation_propagator_orekit.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

import jpype
import orekit_jpype as orekit

from sim.constants import C22, J2, J3, J4, MU_EARTH, OMEGA_EARTH, R_EARTH, S22
from sim.propagators import ForceModel, coe_to_rv, propagate
from sim.seeds import SEED_BLOCKS


def _init_orekit():
    if not jpype.isJVMStarted():
        orekit.initVM()


def _make_rotating_earth_frame(eme2000, epoch):
    """Create a constant-rate Earth-fixed frame rotating at OMEGA_EARTH about +Z."""
    from org.hipparchus.geometry.euclidean.threed import Rotation, RotationConvention, Vector3D
    from org.orekit.frames import Frame, Transform, TransformProvider

    @jpype.JImplements(TransformProvider)
    class ConstantEarthRotation:
        @jpype.JOverride
        def getTransform(self, date):
            dt = float(date.durationFrom(epoch))
            theta = OMEGA_EARTH * dt
            # Frame rotation from ECI to ECEF by +theta about +Z
            rot = Rotation(Vector3D.PLUS_K, theta, RotationConvention.FRAME_TRANSFORM)
            return Transform(date, rot, Vector3D(0.0, 0.0, OMEGA_EARTH))

        @jpype.JOverride
        def getStaticTransform(self, date):
            return self.getTransform(date)

        @jpype.JOverride
        def getKinematicTransform(self, date):
            return self.getTransform(date)

    return Frame(eme2000, ConstantEarthRotation(), "CONST_ECEF", False)


def _orekit_propagate(
    state0: np.ndarray,
    dt: float,
    mode: str,
    cd_am: float = 0.022,
    rho0_ref: float = 6.967e-13,
    h0_ref: float = 500_000.0,
    h_scale_ref: float = 63_822.0,
) -> np.ndarray:
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel, NewtonianAttraction
    from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
    from org.orekit.frames import FramesFactory
    from org.orekit.models.earth.atmosphere import SimpleExponentialAtmosphere
    from org.orekit.orbits import CartesianOrbit, OrbitType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate
    from org.orekit.utils import PVCoordinates

    eme = FramesFactory.getEME2000()
    epoch = AbsoluteDate.J2000_EPOCH
    pos = Vector3D(float(state0[0]), float(state0[1]), float(state0[2]))
    vel = Vector3D(float(state0[3]), float(state0[4]), float(state0[5]))
    orbit = CartesianOrbit(PVCoordinates(pos, vel), eme, epoch, MU_EARTH)

    integrator = DormandPrince853Integrator(1e-3, 60.0, 1e-11, 1e-11)
    prop = NumericalPropagator(integrator)
    prop.setOrbitType(OrbitType.CARTESIAN)
    prop.setInitialState(SpacecraftState(orbit, 1.0))  # 1 kg reference mass so area = area_to_mass

    if mode == "two_body":
        prop.addForceModel(NewtonianAttraction(MU_EARTH))
    else:
        JDouble2D = jpype.JArray(jpype.JDouble, 2)
        c = [[0.0] * 5 for _ in range(5)]
        s = [[0.0] * 5 for _ in range(5)]
        c[0][0] = 1.0
        c[2][0] = -J2
        if mode == "j2_j3_j4_c22":
            c[3][0] = -J3
            c[4][0] = -J4
            c[2][2] = C22
            s[2][2] = S22
        unnorm = GravityFieldFactory.getUnnormalizedProvider(
            R_EARTH, MU_EARTH, TideSystem.UNKNOWN, JDouble2D(c), JDouble2D(s)
        )
        norm = GravityFieldFactory.getNormalizedProvider(unnorm)
        ecef = _make_rotating_earth_frame(eme, epoch)
        # HolmesFeatherstoneAttractionModel includes central term (C00=1)
        prop.addForceModel(HolmesFeatherstoneAttractionModel(ecef, norm))

        if mode == "j2_drag":
            sphere = OneAxisEllipsoid(R_EARTH, 0.0, ecef)
            atmo = SimpleExponentialAtmosphere(sphere, rho0_ref, h0_ref, h_scale_ref)
            # With mass=1.0 kg, area=cd_am / 2.2 and cd=2.2 gives cd*A/m = cd_am
            drag = DragForce(atmo, IsotropicDrag(cd_am / 2.2, 2.2))
            prop.addForceModel(drag)

    final_state = prop.propagate(epoch.shiftedBy(float(dt)))
    pv = final_state.getPVCoordinates(eme)
    p, v = pv.getPosition(), pv.getVelocity()
    return np.array([p.getX(), p.getY(), p.getZ(), v.getX(), v.getY(), v.getZ()], dtype=np.float64)


def run_orekit_validation(
    n_orbits: int = 50,
    seed: int = SEED_BLOCKS["validate_3d_mc"][0] + 5000,
    out_dir: Path = Path("results"),
) -> dict:
    _init_orekit()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    modes = [
        ("two_body", ForceModel(use_j2=False, use_higher_gravity=False, use_drag=False, use_srp=False)),
        ("j2", ForceModel(use_j2=True, use_higher_gravity=False, use_drag=False, use_srp=False)),
        ("j2_j3_j4_c22", ForceModel(use_j2=True, use_higher_gravity=True, use_drag=False, use_srp=False)),
        ("j2_drag_500km", ForceModel(use_j2=True, use_higher_gravity=False, use_drag=True, use_srp=False)),
    ]

    rows = []
    for i in range(n_orbits):
        alt = float(rng.uniform(480e3, 520e3)) if i < n_orbits else 500e3
        alt_full = float(rng.uniform(450e3, 850e3))
        e = float(rng.uniform(0.0, 0.015))
        inc = float(np.deg2rad(rng.uniform(28.0, 99.0)))
        raan = float(rng.uniform(0.0, 2.0 * np.pi))
        argp = float(rng.uniform(0.0, 2.0 * np.pi))
        nu = float(rng.uniform(0.0, 2.0 * np.pi))
        dt = float(rng.uniform(3600.0, 43200.0))  # 1-12 h

        for mode_name, fm in modes:
            # For single-band exponential drag comparison, sample within 500-540 km (where both use H=63.822 km band)
            a = R_EARTH + (float(rng.uniform(505e3, 540e3)) if mode_name == "j2_drag_500km" else alt_full)
            e_use = 0.001 if mode_name == "j2_drag_500km" else e
            x0 = coe_to_rv(a, e_use, inc, raan, argp, nu)

            x_ours = propagate(x0, dt, fm)
            orekit_mode = "j2_drag" if mode_name == "j2_drag_500km" else mode_name
            x_orekit = _orekit_propagate(x0, dt, orekit_mode, cd_am=fm.cd * fm.area_to_mass)

            pos_err = float(np.linalg.norm(x_ours[:3] - x_orekit[:3]))
            vel_err = float(np.linalg.norm(x_ours[3:] - x_orekit[3:]))
            rows.append({
                "orbit_id": i,
                "mode": mode_name,
                "alt_km": (a - R_EARTH) / 1e3,
                "ecc": e_use,
                "inc_deg": float(np.rad2deg(inc)),
                "dt_h": dt / 3600.0,
                "pos_err_m": pos_err,
                "vel_err_m_s": vel_err,
            })

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "validation_propagator_orekit.parquet", index=False)

    summary = {"n_orbits": n_orbits, "orekit_version": "13.1.9.1", "modes": {}}
    print(f"=== Reference Propagator vs Orekit 13.1 (n={n_orbits} LEO orbits, 1-12 h) ===", flush=True)
    for mode_name, _ in modes:
        sub = df[df["mode"] == mode_name]
        s = {
            "pos_err_median_m": float(sub["pos_err_m"].median()),
            "pos_err_p95_m": float(np.percentile(sub["pos_err_m"], 95)),
            "pos_err_max_m": float(sub["pos_err_m"].max()),
            "vel_err_median_m_s": float(sub["vel_err_m_s"].median()),
            "vel_err_max_m_s": float(sub["vel_err_m_s"].max()),
        }
        summary["modes"][mode_name] = s
        print(
            f"{mode_name:14s} | pos_err med={s['pos_err_median_m']:.4f} m, "
            f"p95={s['pos_err_p95_m']:.4f} m, max={s['pos_err_max_m']:.4f} m | "
            f"vel_err max={s['vel_err_max_m_s']:.3e} m/s",
            flush=True,
        )

    with open(out_dir / "validation_propagator_orekit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_orekit_validation()
