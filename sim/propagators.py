"""Modular orbital propagators, force models (R0-R6), and coordinate transforms (SI units)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

from sim.constants import (
    ATMO_H0,
    ATMO_H_SCALE,
    ATMO_RHO0,
    C22,
    DEFAULT_AREA_TO_MASS,
    DEFAULT_CD,
    DEFAULT_CR,
    J2,
    J3,
    J4,
    MU_EARTH,
    OMEGA_EARTH,
    P_SUN_1AU,
    R_EARTH,
    S22,
)


@dataclass(frozen=True)
class ForceModel:
    """Configuration for orbital perturbation forces across regimes R0-R6."""

    use_j2: bool = True
    use_higher_gravity: bool = False
    use_drag: bool = False
    use_srp: bool = False
    use_diurnal_atmo: bool = False  # Held-out R6 atmosphere family
    density_mult: float = 1.0
    cd: float = DEFAULT_CD
    area_to_mass: float = DEFAULT_AREA_TO_MASS
    cr: float = DEFAULT_CR
    sun_dir: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def as_flags(self) -> tuple[bool, bool, bool, bool, bool, float, float, float, float, float, float, float]:
        sx, sy, sz = self.sun_dir
        norm = float(np.sqrt(sx * sx + sy * sy + sz * sz))
        if norm == 0.0:
            sx, sy, sz = 1.0, 0.0, 0.0
        else:
            sx, sy, sz = sx / norm, sy / norm, sz / norm
        return (
            self.use_j2,
            self.use_higher_gravity,
            self.use_drag,
            self.use_srp,
            self.use_diurnal_atmo,
            float(self.density_mult),
            float(self.cd * self.area_to_mass),
            float(self.cr * self.area_to_mass),
            sx,
            sy,
            sz,
            0.0,
        )


def regime_force_model(regime_id: str, rng: np.random.Generator | None = None) -> ForceModel:
    """Return a ForceModel sampled from the declared regime specification (R0-R6)."""
    if rng is None:
        rng = np.random.default_rng(0)
    # Random unit sun vector in ecliptic-like inclination
    phi = rng.uniform(0.0, 2.0 * np.pi)
    dec = rng.uniform(-0.409, 0.409)  # +/- 23.4 deg
    sun_dir = (float(np.cos(dec) * np.cos(phi)), float(np.cos(dec) * np.sin(phi)), float(np.sin(dec)))

    if regime_id == "two_body":
        return ForceModel(use_j2=False, use_drag=False, sun_dir=sun_dir)
    if regime_id == "j2_only":
        return ForceModel(use_j2=True, use_drag=False, sun_dir=sun_dir)
    if regime_id == "R0":
        return ForceModel(use_j2=True, use_drag=True, density_mult=1.0, sun_dir=sun_dir)
    if regime_id == "R1":
        return ForceModel(use_j2=True, use_drag=True, density_mult=float(rng.uniform(1.5, 3.0)), sun_dir=sun_dir)
    if regime_id == "R2":
        bc_mult = float(rng.uniform(0.6, 1.8))
        return ForceModel(
            use_j2=True, use_drag=True, area_to_mass=DEFAULT_AREA_TO_MASS * bc_mult, sun_dir=sun_dir
        )
    if regime_id == "R3":
        return ForceModel(
            use_j2=True,
            use_drag=True,
            use_srp=True,
            cr=float(rng.uniform(1.0, 1.8)),
            area_to_mass=float(rng.uniform(0.005, 0.03)),
            sun_dir=sun_dir,
        )
    if regime_id == "R4":
        return ForceModel(use_j2=True, use_higher_gravity=True, use_drag=True, sun_dir=sun_dir)
    if regime_id == "R5":
        return ForceModel(
            use_j2=True,
            use_higher_gravity=True,
            use_drag=True,
            use_srp=True,
            density_mult=float(rng.uniform(1.5, 3.0)),
            cr=float(rng.uniform(1.0, 1.8)),
            area_to_mass=DEFAULT_AREA_TO_MASS * float(rng.uniform(0.6, 1.8)),
            sun_dir=sun_dir,
        )
    if regime_id == "R6":
        # Held-out atmosphere family (diurnal bulge + higher gravity + SRP)
        return ForceModel(
            use_j2=True,
            use_higher_gravity=True,
            use_drag=True,
            use_srp=True,
            use_diurnal_atmo=True,
            density_mult=float(rng.uniform(1.2, 2.5)),
            sun_dir=sun_dir,
        )
    raise ValueError(f"Unknown regime_id: {regime_id}")


@njit(cache=True)
def _exp_density(alt: float, h0: np.ndarray, rho0: np.ndarray, h_scale: np.ndarray) -> float:
    if alt < 100e3:
        return rho0[0] * np.exp(-(alt - h0[0]) / h_scale[0])
    if alt > 1200e3:
        return 0.0
    idx = 0
    n = len(h0)
    for i in range(n - 1):
        if alt >= h0[i]:
            idx = i
        else:
            break
    if alt >= h0[n - 1]:
        idx = n - 1
    return rho0[idx] * np.exp(-(alt - h0[idx]) / h_scale[idx])


@njit(cache=True)
def _diurnal_density(
    alt: float,
    x: float,
    y: float,
    z: float,
    r: float,
    sx: float,
    sy: float,
    sz: float,
    h0: np.ndarray,
    rho0: np.ndarray,
    h_scale: np.ndarray,
) -> float:
    """Held-out Harris-Priester-style diurnal bulge atmosphere model (R6)."""
    base = _exp_density(alt, h0, rho0, h_scale)
    # Apex lagged 30 deg east of Sun
    c30 = 0.8660254037844386
    s30 = 0.5
    ax = c30 * sx - s30 * sy
    ay = s30 * sx + c30 * sy
    az = sz
    cos_psi = (x * ax + y * ay + z * az) / r
    # Diurnal factor varies smoothly from 0.65 (nightside) to 1.85 (dayside apex)
    bulge = 0.5 * (1.0 + cos_psi)
    factor = 0.65 + 1.20 * (bulge ** 2)
    return base * factor


@njit(cache=True)
def _accel(
    t: float,
    state: np.ndarray,
    use_j2: bool,
    use_higher_gravity: bool,
    use_drag: bool,
    use_srp: bool,
    use_diurnal_atmo: bool,
    density_mult: float,
    cd_am: float,
    cr_am: float,
    sx: float,
    sy: float,
    sz: float,
    h0: np.ndarray,
    rho0: np.ndarray,
    h_scale: np.ndarray,
) -> np.ndarray:
    x, y, z, vx, vy, vz = state[0], state[1], state[2], state[3], state[4], state[5]
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    r3 = r2 * r

    # Two-body central gravity
    mu_r3 = -MU_EARTH / r3
    ax = mu_r3 * x
    ay = mu_r3 * y
    az = mu_r3 * z

    if use_j2 or use_higher_gravity:
        re_r2 = (R_EARTH * R_EARTH) / r2
        z2_r2 = (z * z) / r2
        # J2
        c_j2 = -1.5 * J2 * MU_EARTH * (R_EARTH * R_EARTH) / (r3 * r2)
        f_xy = 1.0 - 5.0 * z2_r2
        f_z = 3.0 - 5.0 * z2_r2
        ax += c_j2 * x * f_xy
        ay += c_j2 * y * f_xy
        az += c_j2 * z * f_z

    if use_higher_gravity:
        # J3 zonal harmonic: U_J3 = -0.5 * J3 * mu * R_E^3 * (5 z^3 / r^7 - 3 z / r^5)
        z_r = z / r
        z2_r2 = z_r * z_r
        r5 = r3 * r2
        r6 = r5 * r
        r7 = r5 * r2
        c_j3 = -2.5 * J3 * MU_EARTH * (R_EARTH ** 3) / r6
        ax += c_j3 * x * (3.0 * z_r - 7.0 * z2_r2 * z_r)
        ay += c_j3 * y * (3.0 * z_r - 7.0 * z2_r2 * z_r)
        az += 0.5 * J3 * MU_EARTH * (R_EARTH ** 3) / r5 * (3.0 - 30.0 * z2_r2 + 35.0 * z2_r2 * z2_r2)

        # J4 zonal harmonic
        c_j4 = (15.0 / 8.0) * J4 * MU_EARTH * (R_EARTH ** 4) / r7
        ax += c_j4 * x * (1.0 - 14.0 * z2_r2 + 21.0 * z2_r2 * z2_r2)
        ay += c_j4 * y * (1.0 - 14.0 * z2_r2 + 21.0 * z2_r2 * z2_r2)
        az += c_j4 * z * (5.0 - (70.0 / 3.0) * z2_r2 + 21.0 * z2_r2 * z2_r2)

        # C22, S22 tesseral harmonics (in ECEF rotated by OMEGA_EARTH * t)
        theta = OMEGA_EARTH * t
        ct = np.cos(theta)
        st = np.sin(theta)
        xe = ct * x + st * y
        ye = -st * x + ct * y
        coeff22 = 3.0 * MU_EARTH * (R_EARTH * R_EARTH) / r5
        xy_term = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
        axe = coeff22 * (2.0 * (C22 * xe + S22 * ye) - 5.0 * xe * xy_term / r2)
        aye = coeff22 * (2.0 * (S22 * xe - C22 * ye) - 5.0 * ye * xy_term / r2)
        aze = coeff22 * (-5.0 * z * xy_term / r2)
        ax += ct * axe - st * aye
        ay += st * axe + ct * aye
        az += aze

    if use_drag:
        alt = r - R_EARTH
        if use_diurnal_atmo:
            rho = density_mult * _diurnal_density(alt, x, y, z, r, sx, sy, sz, h0, rho0, h_scale)
        else:
            rho = density_mult * _exp_density(alt, h0, rho0, h_scale)
        if rho > 0.0:
            # Relative velocity wrt co-rotating atmosphere
            vrx = vx + OMEGA_EARTH * y
            vry = vy - OMEGA_EARTH * x
            vrz = vz
            vrel = np.sqrt(vrx * vrx + vry * vry + vrz * vrz)
            drag_c = -0.5 * rho * cd_am * vrel
            ax += drag_c * vrx
            ay += drag_c * vry
            az += drag_c * vrz

    if use_srp:
        # Cylindrical Earth shadow check
        proj = x * sx + y * sy + z * sz
        in_shadow = False
        if proj < 0.0:
            perp2 = r2 - proj * proj
            if perp2 < R_EARTH * R_EARTH:
                in_shadow = True
        if not in_shadow:
            srp_mag = -P_SUN_1AU * cr_am
            ax += srp_mag * sx
            ay += srp_mag * sy
            az += srp_mag * sz

    out = np.empty(6, dtype=np.float64)
    out[0] = vx
    out[1] = vy
    out[2] = vz
    out[3] = ax
    out[4] = ay
    out[5] = az
    return out


@njit(cache=True)
def _dopri5_integrate(
    y0: np.ndarray,
    t0: float,
    t1: float,
    rtol: float,
    atol: float,
    use_j2: bool,
    use_higher_gravity: bool,
    use_drag: bool,
    use_srp: bool,
    use_diurnal_atmo: bool,
    density_mult: float,
    cd_am: float,
    cr_am: float,
    sx: float,
    sy: float,
    sz: float,
    h0: np.ndarray,
    rho0: np.ndarray,
    h_scale: np.ndarray,
) -> np.ndarray:
    """Adaptive Dormand-Prince 5(4) integrator compiled with Numba."""
    y = y0.copy()
    if t1 == t0:
        return y

    direction = 1.0 if t1 > t0 else -1.0
    t = t0
    span = abs(t1 - t0)
    h = direction * min(30.0, span)

    # Dormand-Prince 5(4) Butcher tableau
    a21 = 1.0 / 5.0
    a31, a32 = 3.0 / 40.0, 9.0 / 40.0
    a41, a42, a43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    a51, a52, a53, a54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    a61, a62, a63, a64, a65 = 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0
    b1, b3, b4, b5, b6 = 35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0
    e1 = 71.0 / 57600.0
    e3 = -71.0 / 16695.0
    e4 = 71.0 / 1920.0
    e5 = -17253.0 / 339200.0
    e6 = 22.0 / 525.0
    e7 = -1.0 / 40.0

    k1 = _accel(t, y, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

    max_steps = 200000
    for _ in range(max_steps):
        rem = (t1 - t) * direction
        if rem <= 1e-12:
            break
        if abs(h) > rem:
            h = direction * rem

        y2 = y + h * a21 * k1
        k2 = _accel(t + 0.2 * h, y2, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

        y3 = y + h * (a31 * k1 + a32 * k2)
        k3 = _accel(t + 0.3 * h, y3, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

        y4 = y + h * (a41 * k1 + a42 * k2 + a43 * k3)
        k4 = _accel(t + 0.8 * h, y4, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

        y5 = y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)
        k5 = _accel(t + (8.0 / 9.0) * h, y5, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

        y6 = y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)
        k6 = _accel(t + h, y6, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

        y_new = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        k7 = _accel(t + h, y_new, use_j2, use_higher_gravity, use_drag, use_srp, use_diurnal_atmo, density_mult, cd_am, cr_am, sx, sy, sz, h0, rho0, h_scale)

        err_norm_sq = 0.0
        for i in range(6):
            err_i = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i])
            scale_i = atol + rtol * max(abs(y[i]), abs(y_new[i]))
            ratio = err_i / scale_i
            err_norm_sq += ratio * ratio
        err_norm = np.sqrt(err_norm_sq / 6.0)

        if err_norm <= 1.0:
            t += h
            y = y_new
            k1 = k7
            if err_norm == 0.0:
                factor = 5.0
            else:
                factor = min(5.0, max(0.2, 0.9 * (err_norm ** -0.2)))
            h *= factor
        else:
            factor = max(0.1, 0.9 * (err_norm ** -0.25))
            h *= factor

    return y


def propagate(
    state0: np.ndarray,
    dt: float,
    model: ForceModel | None = None,
    t0: float = 0.0,
    rtol: float = 1e-11,
    atol: float = 1e-12,
    method: str = "numba_dopri5",
) -> np.ndarray:
    """Propagate a 6D ECI state [x, y, z, vx, vy, vz] (m, m/s) from t0 to t0 + dt."""
    y0 = np.asarray(state0, dtype=np.float64)
    if model is None:
        model = ForceModel()
    flags = model.as_flags()
    if method == "numba_dopri5":
        return _dopri5_integrate(
            y0,
            float(t0),
            float(t0 + dt),
            rtol,
            atol,
            flags[0],
            flags[1],
            flags[2],
            flags[3],
            flags[4],
            flags[5],
            flags[6],
            flags[7],
            flags[8],
            flags[9],
            flags[10],
            ATMO_H0,
            ATMO_RHO0,
            ATMO_H_SCALE,
        )
    if method == "scipy_dop853":
        sol = solve_ivp(
            lambda t, y: _accel(
                t, y, flags[0], flags[1], flags[2], flags[3], flags[4],
                flags[5], flags[6], flags[7], flags[8], flags[9], flags[10],
                ATMO_H0, ATMO_RHO0, ATMO_H_SCALE,
            ),
            (t0, t0 + dt),
            y0,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        return sol.y[:, -1].astype(np.float64)
    raise ValueError(f"Unknown propagator method: {method}")


def coe_to_rv(
    a: float,
    e: float,
    inc: float,
    raan: float,
    argp: float,
    nu: float,
    mu: float = MU_EARTH,
) -> np.ndarray:
    """Convert classical orbital elements (m, rad) to ECI state [r, v] (m, m/s)."""
    p = a * (1.0 - e * e)
    r_pf = (p / (1.0 + e * np.cos(nu))) * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)

    R = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ],
        dtype=np.float64,
    )
    return np.concatenate([R @ r_pf, R @ v_pf])


def rv_to_coe(state: np.ndarray, mu: float = MU_EARTH) -> dict[str, float]:
    """Convert ECI state [r, v] (m, m/s) to classical orbital elements."""
    r_vec = np.asarray(state[:3], dtype=np.float64)
    v_vec = np.asarray(state[3:], dtype=np.float64)
    r = float(np.linalg.norm(r_vec))
    v = float(np.linalg.norm(v_vec))
    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    n = float(np.linalg.norm(n_vec))

    e_vec = ((v * v - mu / r) * r_vec - np.dot(r_vec, v_vec) * v_vec) / mu
    e = float(np.linalg.norm(e_vec))
    energy = 0.5 * v * v - mu / r
    a = -mu / (2.0 * energy)
    inc = float(np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0)))

    if n > 1e-12:
        raan = float(np.arccos(np.clip(n_vec[0] / n, -1.0, 1.0)))
        if n_vec[1] < 0.0:
            raan = 2.0 * np.pi - raan
    else:
        raan = 0.0

    if n > 1e-12 and e > 1e-12:
        argp = float(np.arccos(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0)))
        if e_vec[2] < 0.0:
            argp = 2.0 * np.pi - argp
    else:
        argp = 0.0

    if e > 1e-12:
        nu = float(np.arccos(np.clip(np.dot(e_vec, r_vec) / (e * r), -1.0, 1.0)))
        if np.dot(r_vec, v_vec) < 0.0:
            nu = 2.0 * np.pi - nu
    else:
        nu = 0.0

    return {
        "a": a,
        "e": e,
        "inc": inc,
        "raan": raan,
        "argp": argp,
        "nu": nu,
        "energy": energy,
        "h": h,
    }


def rtn_matrix(state: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix Q_ECI_to_RTN whose rows are R-hat, T-hat, N-hat."""
    r_vec = np.asarray(state[:3], dtype=np.float64)
    v_vec = np.asarray(state[3:], dtype=np.float64)
    r_hat = r_vec / np.linalg.norm(r_vec)
    h_vec = np.cross(r_vec, v_vec)
    n_hat = h_vec / np.linalg.norm(h_vec)
    t_hat = np.cross(n_hat, r_hat)
    return np.vstack([r_hat, t_hat, n_hat])


def specific_energy(state: np.ndarray, mu: float = MU_EARTH) -> float:
    """Two-body specific orbital energy v^2/2 - mu/r."""
    r = float(np.linalg.norm(state[:3]))
    v2 = float(np.dot(state[3:], state[3:]))
    return 0.5 * v2 - mu / r
