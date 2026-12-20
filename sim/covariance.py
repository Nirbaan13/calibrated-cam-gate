"""State Transition Matrix (STM) and covariance propagation (numerical FD + analytic CW)."""

from __future__ import annotations

import numpy as np
from sim.constants import MU_EARTH
from sim.propagators import ForceModel, propagate, rtn_matrix


def cw_stm_rtn(n: float, dt: float) -> np.ndarray:
    """Analytical 6x6 Clohessy-Wiltshire STM in RTN [R, T, N, vR, vT, vN] coordinates."""
    nt = n * dt
    c = np.cos(nt)
    s = np.sin(nt)
    phi = np.zeros((6, 6), dtype=np.float64)

    # Position from position
    phi[0, 0] = 4.0 - 3.0 * c
    phi[1, 0] = 6.0 * (s - nt)
    phi[1, 1] = 1.0
    phi[2, 2] = c

    # Position from velocity
    phi[0, 3] = s / n
    phi[0, 4] = 2.0 * (1.0 - c) / n
    phi[1, 3] = 2.0 * (c - 1.0) / n
    phi[1, 4] = (4.0 * s - 3.0 * nt) / n
    phi[2, 5] = s / n

    # Velocity from position
    phi[3, 0] = 3.0 * n * s
    phi[4, 0] = 6.0 * n * (c - 1.0)
    phi[5, 2] = -n * s

    # Velocity from velocity
    phi[3, 3] = c
    phi[3, 4] = 2.0 * s
    phi[4, 3] = -2.0 * s
    phi[4, 4] = 4.0 * c - 3.0
    phi[5, 5] = c
    return phi


def propagate_stm_fd(
    state0: np.ndarray,
    dt: float,
    model: ForceModel,
    t0: float = 0.0,
    eps_r: float = 1.0,
    eps_v: float = 1e-3,
    central: bool = False,
    rtol: float = 1e-10,
    atol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate nominal state and 6x6 STM via finite differences."""
    s0 = np.asarray(state0, dtype=np.float64)
    s1 = propagate(s0, dt=dt, model=model, t0=t0, rtol=rtol, atol=atol)
    phi = np.empty((6, 6), dtype=np.float64)
    eps = np.array([eps_r, eps_r, eps_r, eps_v, eps_v, eps_v], dtype=np.float64)

    for j in range(6):
        sp = s0.copy()
        sp[j] += eps[j]
        fp = propagate(sp, dt=dt, model=model, t0=t0, rtol=rtol, atol=atol)
        if central:
            sm = s0.copy()
            sm[j] -= eps[j]
            fm = propagate(sm, dt=dt, model=model, t0=t0, rtol=rtol, atol=atol)
            phi[:, j] = (fp - fm) / (2.0 * eps[j])
        else:
            phi[:, j] = (fp - s1) / eps[j]
    return s1, phi


def propagate_covariance_numeric(
    state0: np.ndarray,
    cov0: np.ndarray,
    dt: float,
    model: ForceModel,
    t0: float = 0.0,
    central: bool = False,
    rtol: float = 1e-10,
    atol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate state and 6x6 ECI covariance using numerical STM."""
    s1, phi = propagate_stm_fd(state0, dt=dt, model=model, t0=t0, central=central, rtol=rtol, atol=atol)
    cov1 = phi @ np.asarray(cov0, dtype=np.float64) @ phi.T
    cov1 = 0.5 * (cov1 + cov1.T)
    return s1, cov1, phi


def _eci_to_rtn_jacobian(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 6x6 ECI-to-RTN and RTN-to-ECI Jacobians including rotating-frame Coriolis term."""
    r = state[:3]
    v = state[3:]
    r2 = float(np.dot(r, r))
    h_norm = float(np.linalg.norm(np.cross(r, v)))
    wz = h_norm / r2

    Q = rtn_matrix(state)
    # [omega]_x in RTN coordinates for omega = (0, 0, wz)
    W = np.array([[0.0, -wz, 0.0], [wz, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)

    T = np.zeros((6, 6), dtype=np.float64)
    T[:3, :3] = Q
    T[3:, :3] = -W @ Q
    T[3:, 3:] = Q

    T_inv = np.zeros((6, 6), dtype=np.float64)
    T_inv[:3, :3] = Q.T
    T_inv[3:, :3] = Q.T @ W
    T_inv[3:, 3:] = Q.T
    return T, T_inv


def propagate_covariance_cw(
    state0: np.ndarray,
    state1: np.ndarray,
    cov0_eci: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Fast covariance propagation via analytical CW STM in RTN rotated back to ECI."""
    r0 = float(np.linalg.norm(state0[:3]))
    v0_sq = float(np.dot(state0[3:], state0[3:]))
    a = 1.0 / (2.0 / r0 - v0_sq / MU_EARTH)
    n = float(np.sqrt(MU_EARTH / (max(a, 1e6) ** 3)))

    T0, _ = _eci_to_rtn_jacobian(state0)
    _, T1_inv = _eci_to_rtn_jacobian(state1)

    cov0_rtn = T0 @ np.asarray(cov0_eci, dtype=np.float64) @ T0.T
    phi_cw = cw_stm_rtn(n, dt)
    cov1_rtn = phi_cw @ cov0_rtn @ phi_cw.T
    cov1_eci = T1_inv @ cov1_rtn @ T1_inv.T
    return 0.5 * (cov1_eci + cov1_eci.T)
