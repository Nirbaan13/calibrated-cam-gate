"""Encounter-plane (B-plane) projection and 2D/3D Collision Probability (Pc) evaluators.

Provides two independent 2D Pc implementations (fast 1D eigenbasis Gauss-Legendre
integration and scipy.integrate.dblquad) plus 2D and 3D Monte Carlo validators.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy import integrate

# Precompute 64-point Gauss-Legendre nodes/weights on [-1, 1] for fast, exact 1D integration
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def b_plane_projection(
    r_p: np.ndarray,
    v_p: np.ndarray,
    r_s: np.ndarray,
    v_s: np.ndarray,
    cov_p: np.ndarray,
    cov_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D relative state and combined 3x3 position covariance onto the 2D encounter plane.

    The encounter plane is orthogonal to v_rel = v_p - v_s.
    Returns (mu_2d, cov_2d, basis_2x3).
    """
    r_rel = np.asarray(r_p, dtype=np.float64) - np.asarray(r_s, dtype=np.float64)
    v_rel = np.asarray(v_p, dtype=np.float64) - np.asarray(v_s, dtype=np.float64)
    v_norm = float(np.linalg.norm(v_rel))
    if v_norm < 1e-9:
        raise ValueError("Relative velocity is near zero; short-encounter B-plane undefined.")

    e_v = v_rel / v_norm
    # Choose first in-plane axis along r_rel projected orthogonal to e_v (or fallback axis)
    r_perp = r_rel - np.dot(r_rel, e_v) * e_v
    r_perp_norm = float(np.linalg.norm(r_perp))
    if r_perp_norm > 1e-9:
        e_1 = r_perp / r_perp_norm
    else:
        ref = np.array([1.0, 0.0, 0.0]) if abs(e_v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e_1 = np.cross(e_v, ref)
        e_1 /= np.linalg.norm(e_1)
    e_2 = np.cross(e_v, e_1)
    e_2 /= np.linalg.norm(e_2)

    B = np.vstack([e_1, e_2])  # 2x3
    cov_comb = np.asarray(cov_p, dtype=np.float64) + np.asarray(cov_s, dtype=np.float64)
    mu_2d = B @ r_rel
    cov_2d = B @ cov_comb @ B.T
    # Symmetrize for numerical hygiene
    cov_2d = 0.5 * (cov_2d + cov_2d.T)
    return mu_2d, cov_2d, B


@njit(cache=True)
def _norm_cdf_diff(a: float, b: float) -> float:
    """Compute Phi(b) - Phi(a) accurately even in far tails using erfc."""
    inv_sqrt2 = 0.7071067811865475
    if a >= 0.0 and b >= 0.0:
        return 0.5 * (math.erfc(a * inv_sqrt2) - math.erfc(b * inv_sqrt2))
    if a <= 0.0 and b <= 0.0:
        return 0.5 * (math.erfc(-b * inv_sqrt2) - math.erfc(-a * inv_sqrt2))
    return 0.5 * (math.erf(b * inv_sqrt2) - math.erf(a * inv_sqrt2))


@njit(cache=True)
def _pc_2d_eigen_gl(
    mu_x: float,
    mu_y: float,
    sx: float,
    sy: float,
    R: float,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> float:
    """1D Gauss-Legendre integral over disk of radius R using x = R sin(theta) (smooth integrand)."""
    inv_sqrt2pi_sx = 1.0 / (math.sqrt(2.0 * math.pi) * sx)
    half_pi = 0.5 * math.pi
    total = 0.0
    for i in range(len(nodes)):
        theta = half_pi * nodes[i]
        cos_t = math.cos(theta)
        x = R * math.sin(theta)
        y_lim = R * cos_t
        z = (x - mu_x) / sx
        if z * z > 1400.0:
            continue
        px = inv_sqrt2pi_sx * math.exp(-0.5 * z * z)
        a = (-y_lim - mu_y) / sy
        b = (y_lim - mu_y) / sy
        total += weights[i] * (R * cos_t * half_pi) * px * _norm_cdf_diff(a, b)
    return max(0.0, min(1.0, total))


def pc_2d_fast(mu: np.ndarray, cov: np.ndarray, radius: float) -> float:
    """Fast, machine-accurate 2D encounter-plane Pc via eigen-diagonalization + 1D Gauss-Legendre."""
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)
    # Integrate along the wider axis (larger eigenvalue) for smoothest integrand
    mu_rot = eigvecs.T @ mu
    sx = float(np.sqrt(eigvals[1]))
    sy = float(np.sqrt(eigvals[0]))
    return float(_pc_2d_eigen_gl(float(mu_rot[1]), float(mu_rot[0]), sx, sy, float(radius), _GL_NODES, _GL_WEIGHTS))


def pc_2d_dblquad(mu: np.ndarray, cov: np.ndarray, radius: float) -> float:
    """Independent 2D Pc via scipy.integrate.dblquad (Appendix A.3 reference implementation)."""
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    sinv = np.linalg.inv(cov)
    det = float(np.linalg.det(cov))
    norm = 1.0 / (2.0 * np.pi * np.sqrt(det))

    def integrand(y: float, x: float) -> float:
        d0 = x - mu[0]
        d1 = y - mu[1]
        q = d0 * (sinv[0, 0] * d0 + sinv[0, 1] * d1) + d1 * (sinv[1, 0] * d0 + sinv[1, 1] * d1)
        return norm * math.exp(-0.5 * q)

    val, _ = integrate.dblquad(
        integrand,
        -radius,
        radius,
        lambda x: -math.sqrt(max(0.0, radius * radius - x * x)),
        lambda x: math.sqrt(max(0.0, radius * radius - x * x)),
        epsabs=1e-12,
        epsrel=1e-9,
    )
    return float(max(0.0, min(1.0, val)))


def pc_2d_montecarlo(
    mu: np.ndarray,
    cov: np.ndarray,
    radius: float,
    n_samples: int = 1_000_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Direct 2D Monte Carlo estimator for Pc; returns (pc_hat, standard_error)."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.asarray(cov, dtype=np.float64))
    z = rng.standard_normal((n_samples, 2))
    pts = z @ L.T + np.asarray(mu, dtype=np.float64)
    hits = int(np.sum(pts[:, 0] ** 2 + pts[:, 1] ** 2 <= radius * radius))
    p_hat = hits / n_samples
    se = math.sqrt(max(p_hat * (1.0 - p_hat), 1e-18) / n_samples)
    return p_hat, se


def pc_3d_linear_montecarlo(
    r_p: np.ndarray,
    v_p: np.ndarray,
    r_s: np.ndarray,
    v_s: np.ndarray,
    cov_p_6x6: np.ndarray,
    cov_s_6x6: np.ndarray,
    radius: float,
    n_samples: int = 200_000,
    seed: int = 0,
) -> tuple[float, float]:
    """3D short-encounter Monte Carlo over 6D state uncertainty (linear relative motion around TCA).

    Validates the 2D encounter-plane assumption on a subset of scenarios.
    """
    rng = np.random.default_rng(seed)
    cov_rel = np.asarray(cov_p_6x6, dtype=np.float64) + np.asarray(cov_s_6x6, dtype=np.float64)
    # Regularize slightly in case of numerical semi-definiteness
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_rel + cov_rel.T))
    eigvals = np.maximum(eigvals, 0.0)
    sqrt_cov = eigvecs @ np.diag(np.sqrt(eigvals))

    r_rel0 = np.asarray(r_p, dtype=np.float64) - np.asarray(r_s, dtype=np.float64)
    v_rel0 = np.asarray(v_p, dtype=np.float64) - np.asarray(v_s, dtype=np.float64)

    z = rng.standard_normal((n_samples, 6))
    dx = z @ sqrt_cov.T
    dr = r_rel0[None, :] + dx[:, :3]
    dv = v_rel0[None, :] + dx[:, 3:]

    # Closest approach time dt* = -(dr . dv) / ||dv||^2
    dv2 = np.sum(dv * dv, axis=1)
    dt_star = -np.sum(dr * dv, axis=1) / np.maximum(dv2, 1e-12)
    r_min = dr + dt_star[:, None] * dv
    dist2 = np.sum(r_min * r_min, axis=1)
    hits = int(np.sum(dist2 <= radius * radius))
    p_hat = hits / n_samples
    se = math.sqrt(max(p_hat * (1.0 - p_hat), 1e-18) / n_samples)
    return p_hat, se


def safe_log10_pc(pc: float, floor: float = 1e-30) -> float:
    """Compute log10(max(pc, floor)) safely without -inf or NaN."""
    return float(math.log10(max(float(pc), floor)))
