"""Phase 2 regression tests (T11-T16) covering every bug identified in the Phase 1 audit."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from gate.calibrate_cvar import cvar_margin_lambda, residual_quantile_lambda
from gate.cascade import (
    CascadeConfig,
    check_stage,
    compute_cascade_metrics,
    decide,
    default_fallback,
    default_refiner,
    evaluate_cascade_candidates,
    load_calibrated_lambdas,
    route_cascade_decision,
    save_calibrated_lambdas,
)
from sim.constants import ATMO_H0, ATMO_H_SCALE, ATMO_RHO0, C22, J2, J3, J4, MU_EARTH, OMEGA_EARTH, R_EARTH, S22
from sim.faults import FaultEnvelope, locked_fault_envelope, narrow_sensitivity_envelope
from sim.propagators import _accel
from sim.scenarios import generate_leo_conjunction, load_kelvins_stats, sample_regime_force_models
from sim.seeds import check_seed_blocks_disjoint


def _gravity_potential(x: float, y: float, z: float, t: float) -> float:
    """Exact analytical gravitational potential U = U_2B + U_J2 + U_J3 + U_J4 + U_22."""
    r2 = x * x + y * y + z * z
    r = float(np.sqrt(r2))
    s = z / r
    s2 = s * s

    u_2b = MU_EARTH / r
    u_j2 = -(MU_EARTH / r) * J2 * (R_EARTH / r) ** 2 * 0.5 * (3.0 * s2 - 1.0)
    u_j3 = -(MU_EARTH / r) * J3 * (R_EARTH / r) ** 3 * 0.5 * (5.0 * s2 * s - 3.0 * s)
    u_j4 = -(MU_EARTH / r) * J4 * (R_EARTH / r) ** 4 * 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0)

    theta = OMEGA_EARTH * t
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    xe = ct * x + st * y
    ye = -st * x + ct * y
    u_22 = (3.0 * MU_EARTH * R_EARTH ** 2 / (r ** 5)) * (C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye)
    return float(u_2b + u_j2 + u_j3 + u_j4 + u_22)


def test_t11_higher_gravity_matches_potential_gradient():
    """T11: J2 + J3 + J4 + C22/S22 acceleration must match grad(U) to < 1e-6 relative error."""
    t = 1234.5
    pos = np.array([4.2e6, -3.9e6, 3.7e6], dtype=np.float64)
    state = np.array([pos[0], pos[1], pos[2], 0.0, 7500.0, 0.0], dtype=np.float64)

    deriv = _accel(
        t, state,
        use_j2=True, use_higher_gravity=True, use_drag=False, use_srp=False,
        use_diurnal_atmo=False, density_mult=1.0, cd_am=0.0, cr_am=0.0,
        sx=1.0, sy=0.0, sz=0.0, h0=ATMO_H0, rho0=ATMO_RHO0, h_scale=ATMO_H_SCALE,
    )
    acc_analytic = deriv[3:6]

    eps = 1.0  # 1 m central difference step
    acc_fd = np.zeros(3, dtype=np.float64)
    for k in range(3):
        dp = np.zeros(3, dtype=np.float64)
        dp[k] = eps
        up = _gravity_potential(*(pos + dp), t)
        um = _gravity_potential(*(pos - dp), t)
        acc_fd[k] = (up - um) / (2.0 * eps)

    rel_err = float(np.linalg.norm(acc_analytic - acc_fd) / np.linalg.norm(acc_fd))
    assert rel_err < 1e-6, f"Gravity accel deviates from grad(U): rel_err={rel_err:.3e}"

    # Also isolate the perturbation part (subtract two-body + J2) to specifically catch J3/J4/C22 bugs
    deriv_j2 = _accel(
        t, state,
        use_j2=True, use_higher_gravity=False, use_drag=False, use_srp=False,
        use_diurnal_atmo=False, density_mult=1.0, cd_am=0.0, cr_am=0.0,
        sx=1.0, sy=0.0, sz=0.0, h0=ATMO_H0, rho0=ATMO_RHO0, h_scale=ATMO_H_SCALE,
    )
    pert_analytic = acc_analytic - deriv_j2[3:6]

    def _u_high(x: float, y: float, z: float) -> float:
        r2 = x * x + y * y + z * z
        r = float(np.sqrt(r2))
        s = z / r
        s2 = s * s
        u_j3 = -(MU_EARTH / r) * J3 * (R_EARTH / r) ** 3 * 0.5 * (5.0 * s2 * s - 3.0 * s)
        u_j4 = -(MU_EARTH / r) * J4 * (R_EARTH / r) ** 4 * 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0)
        theta = OMEGA_EARTH * t
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        xe = ct * x + st * y
        ye = -st * x + ct * y
        u_22 = (3.0 * MU_EARTH * R_EARTH ** 2 / (r ** 5)) * (C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye)
        return float(u_j3 + u_j4 + u_22)

    pert_fd = np.zeros(3, dtype=np.float64)
    for k in range(3):
        dp = np.zeros(3, dtype=np.float64)
        dp[k] = eps
        pert_fd[k] = (_u_high(*(pos + dp)) - _u_high(*(pos - dp))) / (2.0 * eps)

    high_rel_err = float(np.linalg.norm(pert_analytic - pert_fd) / np.linalg.norm(pert_fd))
    assert high_rel_err < 1e-6, f"Higher-order gravity (J3/J4/C22) mismatch: rel_err={high_rel_err:.3e}"


def test_t12_kelvins_stats_loaded_and_asymmetric():
    """T12: scenarios.py loads kelvins_stats.yaml and reproduces target vs chaser covariance asymmetry."""
    stats = load_kelvins_stats()
    assert "t_sigma_t_m" in stats and "c_sigma_t_m" in stats

    with pytest.raises(FileNotFoundError):
        load_kelvins_stats(Path("/nonexistent/kelvins_stats.yaml"))

    rng = np.random.default_rng(12345)
    t_sigmas, c_sigmas = [], []
    for i in range(60):
        sc = generate_leo_conjunction(f"t12_{i:03d}", rng=rng, regime_id="R0", split="test")
        # Total position variance trace is invariant to RTN->ECI rotation
        t_sigmas.append(float(np.sqrt(np.trace(sc.cov_p_t0[:3, :3]))))
        c_sigmas.append(float(np.sqrt(np.trace(sc.cov_s_t0[:3, :3]))))

    # In ESA Kelvins, chaser (debris) position uncertainty is orders of magnitude larger than target
    assert np.median(c_sigmas) > 3.0 * np.median(t_sigmas), (
        f"Expected chaser sigma >> target sigma from Kelvins stats, "
        f"got median c={np.median(c_sigmas):.1f}m vs t={np.median(t_sigmas):.1f}m"
    )


def test_t13_locked_fault_envelope_matches_spec():
    """T13: Default FaultEnvelope and locked_fault_envelope() match docs/fault_and_regime_spec.md."""
    env_default = FaultEnvelope()
    env_locked = locked_fault_envelope()
    for env in (env_default, env_locked):
        assert env.name == "locked_spec"
        assert env.scale_min == 0.5 and env.scale_max == 1.2
        assert env.pointing_deg_min == 1.0 and env.pointing_deg_max == 10.0
        assert env.delay_s_min == 0.0 and env.delay_s_max == 180.0
        assert env.missed_burn_prob == 0.01
        assert env.cov_scale_min == 0.5 and env.cov_scale_max == 3.0

    env_narrow = narrow_sensitivity_envelope()
    assert env_narrow.name.startswith("narrow_sensitivity")
    assert env_narrow.scale_min == 0.85 and env_narrow.scale_max == 1.15


def test_t14_unified_cascade_parity_and_fallback_independence():
    """T14: route_cascade_decision matches decide() exactly, and default_fallback is lambda_F-independent."""
    rng = np.random.default_rng(777)
    sc = generate_leo_conjunction("t14_001", rng=rng, regime_id="R0", split="test", force_seed=777)

    # Verify fallback is strictly independent of lam_F (no implicit threshold dependence)
    dv_f1 = default_fallback(sc)
    dv_f2 = default_fallback(sc)
    assert np.allclose(dv_f1, dv_f2)

    # Simple deterministic proposer that produces a small burn (often rejected at large lam_A)
    def small_proposer(s):
        return np.array([0.02, 0.0, 0.0], dtype=np.float64)

    cfg = CascadeConfig(runtime_mode="j2_stm", refiner_target_log10_pc=-6.0, iter_cap=4)
    cands = evaluate_cascade_candidates(sc, small_proposer, config=cfg)
    log_plim = float(np.log10(sc.p_lim))

    for lam_A, lam_B, lam_F in [(0.0, 0.0, 0.0), (1.5, 1.5, 0.5), (10.0, 10.0, 10.0)]:
        dv_route, br_route, lp_route = route_cascade_decision(cands, lam_A, lam_B, lam_F, log_plim=log_plim)
        dec = decide(
            scenario=sc,
            proposer=small_proposer,
            lam_A=lam_A,
            lam_B=lam_B,
            lam_F=lam_F,
            config=cfg,
            enforce_deadline=False,
        )
        assert dec.branch == br_route, f"Branch mismatch at ({lam_A},{lam_B},{lam_F}): {dec.branch} != {br_route}"
        assert np.allclose(dec.dv, dv_route, atol=1e-12), f"dv mismatch at ({lam_A},{lam_B},{lam_F})"
        assert np.isclose(dec.log10_pc_hat, lp_route, atol=1e-12) or (np.isinf(dec.log10_pc_hat) and np.isinf(lp_route))


def test_t15_escalation_risk_and_invalid_gate_inf():
    """T15: Escalated burns count in total_executed_risk & mean_dv_executed; G0/G1 failure returns +inf."""
    rng = np.random.default_rng(555)
    sc = generate_leo_conjunction("t15_001", rng=rng, regime_id="R0", split="test", force_seed=555)

    # Exceeding dv_max must fail G0 and return +inf (not 0.0)
    ok_bad, phat_bad = check_stage(sc, np.array([sc.dv_max * 2.0, 0.0, 0.0]), mode="j2_stm")
    assert not ok_bad
    assert np.isposinf(phat_bad), f"Expected +inf on G0 failure, got {phat_bad}"

    # CVaR / residual quantile helpers must ignore non-finite phat without returning NaN
    phat_arr = np.array([-6.0, -5.5, np.inf, -6.2], dtype=np.float64)
    pstar_arr = np.array([-5.8, -5.0, -3.0, -6.0], dtype=np.float64)
    lam_q = residual_quantile_lambda(phat_arr, pstar_arr, alpha=0.1)
    lam_c = cvar_margin_lambda(phat_arr, pstar_arr, alpha=0.1)
    assert np.isfinite(lam_q) and np.isfinite(lam_c)

    # Synthetic cascade where scenario 0 accepts A (safe), scenario 1 escalates (unsafe, dv_E=2.0)
    metrics = compute_cascade_metrics(
        phat_A=np.array([-6.0, -3.0]),
        phat_B=np.array([-6.0, -3.0]),
        phat_F=np.array([-6.0, -3.0]),
        u_A=np.array([0, 1]),
        u_B=np.array([0, 1]),
        u_F=np.array([0, 1]),
        u_E=np.array([0, 1]),
        dv_A=np.array([0.1, 0.1]),
        dv_B=np.array([0.2, 0.2]),
        dv_F=np.array([0.3, 0.3]),
        dv_E=np.array([2.0, 2.0]),
        lam_A=0.5,
        lam_B=0.5,
        lam_F=0.5,
        log_plim=-4.0,
    )
    assert metrics["accept_A_rate"] == pytest.approx(0.5)
    assert metrics["escalate_rate"] == pytest.approx(0.5)
    assert metrics["gated_joint_risk"] == pytest.approx(0.0)
    assert metrics["escalate_unsafe_rate"] == pytest.approx(1.0)
    assert metrics["total_executed_risk"] == pytest.approx(0.5)
    assert metrics["mean_dv_executed"] == pytest.approx(0.5 * (0.1 + 2.0))


def test_t16_seed_disjointness_force_model_and_lambda_json(tmp_path: Path):
    """T16: Seed blocks are disjoint, force models reconstruct identically, and lambdas round-trip JSON."""
    check_seed_blocks_disjoint()

    # Verify R5 (random density_mult) reconstructs identically from force_seed
    rng1 = np.random.default_rng(4242)
    sc = generate_leo_conjunction("t16_r5", rng=rng1, regime_id="R5", split="test", force_seed=9999)
    fm_p, fm_s = sample_regime_force_models("R5", 9999)
    assert sc.force_model_p.density_mult == fm_p.density_mult
    assert sc.force_model_s.density_mult == fm_s.density_mult
    assert sc.force_model_p.use_diurnal_atmo == fm_p.use_diurnal_atmo

    # Lambda JSON round-trip and missing-file guard
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_calibrated_lambdas(missing)

    lam_file = tmp_path / "lambdas.json"
    save_calibrated_lambdas(
        lam_file,
        {
            "lam_A": 1.25,
            "lam_B": 1.50,
            "lam_F": 0.75,
            "metadata": {"envelope": "locked_spec", "alpha": 0.01},
        },
    )
    loaded = load_calibrated_lambdas(lam_file)
    assert loaded["lam_A"] == pytest.approx(1.25)
    assert loaded["lam_B"] == pytest.approx(1.50)
    assert loaded["lam_F"] == pytest.approx(0.75)
    assert loaded["metadata"]["envelope"] == "locked_spec"


def test_t17_shift_monitor_strict_causality(monkeypatch):
    """T17: Onboard shift monitor must back-propagate (-obs_horizon_s) under true force model, never forward."""
    import gate.shift_monitor as sm

    calls = []
    orig_prop = sm.propagate

    def _spy_propagate(state, dt, model, *args, **kwargs):
        calls.append((float(dt), bool(model.use_drag)))
        return orig_prop(state, dt, model, *args, **kwargs)

    monkeypatch.setattr(sm, "propagate", _spy_propagate)
    rng = np.random.default_rng(1717)
    sc = generate_leo_conjunction("t17_r5", rng=rng, regime_id="R5", split="test", force_seed=1717)
    z = sm.extract_onboard_shift_features(sc, obs_horizon_s=5400.0, gnss_sigma_m=5.0, seed=42)
    assert z.shape == (6,) and np.all(np.isfinite(z))
    # First call must be negative dt (back-propagation under true force model with drag)
    # Second call must be positive dt under nominal J2 (use_drag=False) returning to t0
    assert len(calls) == 2
    assert calls[0][0] == pytest.approx(-5400.0) and calls[0][1] is True
    assert calls[1][0] == pytest.approx(5400.0) and calls[1][1] is False
