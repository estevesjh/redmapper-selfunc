"""Unit tests for Step-1 blind random-sky Cox-Levy calibration."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from numpy.typing import NDArray
from pydantic import ValidationError

from redmapper_selfunc.selection import (
    CosmologyDependentLssConfig,
    CosmologyFreeExpPLConfig,
    RandomSkyCalibrationConfig,
    RandomSkySightlineSample,
    SingleGalaxyJumpConfig,
    SingleGalaxyJumpDistribution,
    calibrate_random_sky_cox_levy,
    compute_single_galaxy_jump_distribution,
    detrend_random_richness_vs_redshift,
    discrete_tempered_group_jump_weights,
    evaluate_cox_levy_lognormal_pdf,
    extrapolate_disjoint_pair_lss_variance,
    redmapper_schechter_luminosity_filter,
)
from redmapper_selfunc.survey.red_sequence import des_y3_mstar_z
from redmapper_selfunc.utils.run_config import CosmologyConfig

FloatArray = NDArray[np.float64]


def _make_blind_jump_dist(lambda_cut: float = 20.0) -> SingleGalaxyJumpDistribution:
    def _m_star(z: float) -> float:
        return float(des_y3_mstar_z(z))

    def _lum_norm(z: float, max_mag: float) -> float:
        ms = _m_star(z)
        m_g = np.linspace(max(ms - 4.0, 12.0), max_mag, 200, dtype=np.float64)
        raw = redmapper_schechter_luminosity_filter(m_g, m_star=ms, alpha_lum=-1.0, lum_norm=1.0)
        return float(np.trapezoid(raw, m_g))

    def _sigma_g(z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
        ms = _m_star(z)
        return np.asarray(
            18.0 * np.power(10.0, 0.36 * np.clip(refmag - ms, -3.5, 3.0)) * (0.25 + 0.08 * np.sqrt(chisq)),
            dtype=np.float64,
        )

    return compute_single_galaxy_jump_distribution(
        lambda_cut=lambda_cut,
        z_lo=0.38,
        z_hi=0.50,
        m_star_fn=_m_star,
        lum_norm_fn=_lum_norm,
        sigma_g_deg2_fn=_sigma_g,
        config=SingleGalaxyJumpConfig(n_z_nodes=4, n_r_nodes=32, n_mag_nodes=24),
    )


def test_blind_input_firewall_rejects_truth_keys() -> None:
    rng = np.random.default_rng(101)
    base = {
        "lambda_cut": 20.0,
        "z_min": 0.38,
        "z_max": 0.50,
        "z_rnd": rng.uniform(0.38, 0.50, 50),
        "lambda_rnd": rng.exponential(4.0, 50),
    }
    sample = RandomSkySightlineSample.model_validate(base)
    assert sample.r_cal_over_rcut == 2.6

    for forbidden_key in ("M200m", "halo_uid", "lam_tr", "z_cos"):
        bad = dict(base)
        bad[forbidden_key] = np.zeros(50)
        with pytest.raises(ValidationError):
            RandomSkySightlineSample.model_validate(bad)

    # Disjoint separation must exceed 2 R_cut
    with pytest.raises(ValidationError):
        RandomSkySightlineSample.model_validate({**base, "r_cal_over_rcut": 1.8})

    # Discriminated union switches cleanly and enforces extra="forbid"
    cfg_free = RandomSkyCalibrationConfig.model_validate({"lss": {"mode": "cosmology_free_exppl", "gamma": 1.70}})
    assert isinstance(cfg_free.lss, CosmologyFreeExpPLConfig)
    assert cfg_free.lss.gamma == 1.70

    cfg_cosmo = RandomSkyCalibrationConfig.model_validate(
        {"lss": {"mode": "cosmology_dependent", "power_spectrum": "linear"}}
    )
    assert isinstance(cfg_cosmo.lss, CosmologyDependentLssConfig)
    assert cfg_cosmo.lss.power_spectrum == "linear"

    with pytest.raises(ValidationError):
        RandomSkyCalibrationConfig.model_validate({"lss": {"mode": "cosmology_free_exppl", "Omega_m0": 0.3}})


def test_redshift_detrending_under_steep_slope() -> None:
    rng = np.random.default_rng(2027)
    n = 30000
    z_rnd = rng.uniform(0.50, 0.65, n)
    u = (z_rnd - 0.50) / 0.15
    # Steep nonlinear z-trend climbing from 4.8 to 7.4 across [0.50, 0.65)
    lam_bar_true = 4.8 + 1.8 * u + 0.8 * (u**2)

    var_true = 6.25
    cov_pair_true = 0.85
    sig = math.sqrt(var_true)
    rho = cov_pair_true / var_true
    g0 = rng.standard_normal(n)
    g1 = rng.standard_normal(n)
    lam_1 = lam_bar_true + sig * g0
    lam_2 = lam_bar_true + sig * (rho * g0 + math.sqrt(1.0 - rho * rho) * g1)

    raw_var = float(np.var(lam_1))
    raw_cov = float(np.cov(lam_1, lam_2, ddof=0)[0, 1])
    assert raw_var > var_true + 0.45
    assert raw_cov > cov_pair_true + 0.45

    det = detrend_random_richness_vs_redshift(z_rnd, lam_1, lambda_rnd_pair=lam_2, poly_deg=2)
    assert det.pair_residuals is not None
    det_var = float(np.var(det.residuals))
    det_cov = float(np.mean(det.residuals * det.pair_residuals))
    assert math.isclose(det_var, var_true, rel_tol=0.03)
    assert math.isclose(det_cov, cov_pair_true, rel_tol=0.05)


def test_swappable_lss_extrapolation_cosmo_and_zero_drift_exppl() -> None:
    rng = np.random.default_rng(77)
    n = 8000
    z_rnd = rng.uniform(0.38, 0.50, n)
    shared = rng.normal(0.0, 0.9, n)
    lam_1 = np.maximum(4.5 + shared + rng.normal(0.0, 2.0, n), 0.0)
    lam_2 = np.maximum(4.5 + shared + rng.normal(0.0, 2.0, n), 0.0)
    sample = RandomSkySightlineSample(
        lambda_cut=20.0,
        z_min=0.38,
        z_max=0.50,
        z_rnd=z_rnd,
        lambda_rnd=lam_1,
        lambda_rnd_pair=lam_2,
        r_cal_over_rcut=2.6,
    )

    cosmo_cfg = CosmologyConfig(H0=70.0, Omega_m0=0.30, Omega_b0=0.048, sigma_8=0.81, n_s=0.96)
    astropy_cosmo = FlatLambdaCDM(H0=70.0, Om0=0.30, Ob0=0.048)

    res_nl = extrapolate_disjoint_pair_lss_variance(
        sample,
        CosmologyDependentLssConfig(cosmology=cosmo_cfg, power_spectrum="nonlinear", n_mc_pairs=8000),
    )
    res_astropy = extrapolate_disjoint_pair_lss_variance(
        sample,
        CosmologyDependentLssConfig(
            cosmology=astropy_cosmo,
            sigma_8=0.81,
            n_s=0.96,
            power_spectrum="nonlinear",
            n_mc_pairs=8000,
        ),
    )
    res_lin = extrapolate_disjoint_pair_lss_variance(
        sample,
        CosmologyDependentLssConfig(cosmology=cosmo_cfg, power_spectrum="linear", n_mc_pairs=8000),
    )
    res_wing = extrapolate_disjoint_pair_lss_variance(
        sample,
        CosmologyDependentLssConfig(
            cosmology=cosmo_cfg,
            power_spectrum="nonlinear",
            wing_fraction=0.25,
            wing_sigma_ratio=2.2,
            n_mc_pairs=8000,
        ),
    )

    assert res_nl.alpha_lss > 1.0
    assert res_lin.alpha_lss > 1.0
    assert res_wing.alpha_lss > 1.0
    assert res_nl.var_lss > res_nl.cov_lss_cal > 0.0
    assert res_nl.b_bar_lambda is not None and 0.5 < res_nl.b_bar_lambda < 10.0
    assert "fiducial cosmology" in res_nl.cosmology_note
    assert "linear P(k)" in res_lin.cosmology_note
    assert math.isclose(res_nl.alpha_lss, res_astropy.alpha_lss, rel_tol=1e-14)
    assert math.isclose(res_nl.var_lss, res_astropy.var_lss, rel_tol=1e-14)
    assert res_astropy.b_bar_lambda is not None
    assert math.isclose(res_nl.b_bar_lambda, res_astropy.b_bar_lambda, rel_tol=1e-14)

    # Cosmology-dependent responds to changing cosmology; ExpPL has exact 0.0000 drift
    cosmo_alt = CosmologyConfig(H0=67.4, Omega_m0=0.315, Omega_b0=0.049, sigma_8=0.76, n_s=0.965)
    res_nl_alt = extrapolate_disjoint_pair_lss_variance(
        sample,
        CosmologyDependentLssConfig(cosmology=cosmo_alt, power_spectrum="nonlinear", n_mc_pairs=8000),
    )
    assert res_nl_alt.b_bar_lambda is not None
    assert not math.isclose(res_nl.xi_ww_0, res_nl_alt.xi_ww_0, rel_tol=1e-3)
    assert not math.isclose(res_nl.b_bar_lambda, res_nl_alt.b_bar_lambda, rel_tol=1e-3)

    exppl_cfg_a = CosmologyFreeExpPLConfig(n_mc_pairs=8000)
    exppl_cfg_b = CosmologyFreeExpPLConfig(n_mc_pairs=8000)
    exppl_explicit_pi = CosmologyFreeExpPLConfig(sigma_pi_hiMpc=180.0, n_mc_pairs=8000)
    res_free_a = extrapolate_disjoint_pair_lss_variance(sample, exppl_cfg_a)
    res_free_b = extrapolate_disjoint_pair_lss_variance(sample, exppl_cfg_b)
    res_free_pi = extrapolate_disjoint_pair_lss_variance(sample, exppl_explicit_pi)
    assert res_free_a.alpha_lss > 1.0
    assert res_free_a.b_bar_lambda is None
    assert "fixed flat Omega_m0=0.30 geometric dchi/dz" in res_free_a.cosmology_note
    assert "explicit sigma_pi_hiMpc" in res_free_pi.cosmology_note
    assert res_free_pi.alpha_lss > 1.0
    assert res_free_pi.b_bar_lambda is None
    assert abs(res_free_a.alpha_lss - res_free_b.alpha_lss) == 0.0
    assert abs(res_free_a.sigma_lss_sq - res_free_b.sigma_lss_sq) == 0.0


def test_discrete_tempered_group_jump_weights_exact_cell_integration() -> None:
    dx = 0.05
    n_fft = 4096
    x_grid = np.arange(n_fft, dtype=np.float64) * dx
    w_star = 3.8

    weffs: dict[float, float] = {}
    for alpha in (-0.50, -0.20, -0.001, 0.0, 0.001, 0.50, 1.50, 4.0):
        nu = discrete_tempered_group_jump_weights(dx, n_fft, alpha, w_star)
        assert nu.shape == (n_fft,)
        assert nu[0] == 0.0
        assert np.all(nu >= 0.0)
        assert math.isclose(float(np.sum(x_grid * nu)), 1.0, rel_tol=1e-13, abs_tol=1e-14)
        weff = float(np.sum((x_grid**2) * nu))
        weffs[alpha] = weff
        expected = (alpha + 1.0) * w_star
        assert math.isclose(weff, expected, rel_tol=3e-3)

    # Smooth continuity across alpha_grp = 0 (no tempered-Gamma discontinuity at 0+)
    assert abs(weffs[0.001] - weffs[0.0]) < 0.01
    assert abs(weffs[-0.001] - weffs[0.0]) < 0.01

    # Upper rank truncation lowers dispersion; lower truncation raises dispersion
    nu_hi = discrete_tempered_group_jump_weights(dx, n_fft, -0.20, w_star, w_max_grp=10.0)
    assert math.isclose(float(np.sum(x_grid * nu_hi)), 1.0, rel_tol=1e-13)
    assert np.all(nu_hi[x_grid > 10.0 + 0.5 * dx] == 0.0)
    assert float(np.sum((x_grid**2) * nu_hi)) < weffs[-0.20]

    nu_lo = discrete_tempered_group_jump_weights(dx, n_fft, -0.20, w_star, w_min_grp=0.5)
    assert math.isclose(float(np.sum(x_grid * nu_lo)), 1.0, rel_tol=1e-13)
    assert np.all(nu_lo[x_grid < 0.5 - 0.5 * dx] == 0.0)
    assert float(np.sum((x_grid**2) * nu_lo)) > weffs[-0.20]

    # Out-of-domain alpha_grp rejected
    with pytest.raises(ValueError):
        discrete_tempered_group_jump_weights(dx, n_fft, -0.75, w_star)
    with pytest.raises(ValueError):
        discrete_tempered_group_jump_weights(dx, n_fft, 4.1, w_star)


def test_cox_levy_pdf_exact_moment_conservation() -> None:
    jump = _make_blind_jump_dist(lambda_cut=20.0)
    for alpha_grp in (-0.25, 0.50):
        ev = evaluate_cox_levy_lognormal_pdf(
            jump,
            lambda_rnd=5.0,
            f_1g=0.68,
            alpha_grp=alpha_grp,
            w_star_grp=3.5,
            sigma_lss_sq=0.05,
            n_fft=4096,
        )
        assert math.isclose(float(np.sum(ev.pmf)), 1.0, abs_tol=1e-12)
        mean_fft = float(np.sum(ev.pmf * ev.x_grid))
        var_fft = float(np.sum(ev.pmf * ((ev.x_grid - mean_fft) ** 2)))
        assert math.isclose(mean_fft, 5.0, rel_tol=1e-6)
        assert math.isclose(var_fft, ev.var_1g + ev.var_grp + ev.var_lss, rel_tol=1e-5)


def test_synthetic_monte_carlo_blind_recovery() -> None:
    rng = np.random.default_rng(20270101)
    jump = _make_blind_jump_dist(lambda_cut=20.0)

    lam_true = 5.2
    f_1g_true = 0.68
    alpha_grp_true = -0.20
    w_star_true = 3.8
    sigma_lss_sq_true = 0.055

    # Exact ExpPL extrapolation factor for this slice
    exppl_cfg = CosmologyFreeExpPLConfig(n_mc_pairs=8000)
    n_syn = 24000
    z_rnd = rng.uniform(0.38, 0.50, n_syn)

    # First obtain exact alpha_lss from ExpPL on a probe sample so synthetic pairs have exact cov_cal
    probe = RandomSkySightlineSample(
        lambda_cut=20.0,
        z_min=0.38,
        z_max=0.50,
        z_rnd=z_rnd[:100],
        lambda_rnd=np.full(100, lam_true),
        lambda_rnd_pair=np.full(100, lam_true),
    )
    alpha_true = extrapolate_disjoint_pair_lss_variance(probe, exppl_cfg).alpha_lss

    # Draw correlated bivariate Log-Normal LSS fields (Y1, Y2) with Var(Y)=sigma_lss_sq_true,
    # Cov(Y1, Y2) = sigma_lss_sq_true / alpha_true
    s2 = math.log1p(sigma_lss_sq_true)
    cov_g = math.log1p(sigma_lss_sq_true / alpha_true)
    rho_g = cov_g / s2
    sg = math.sqrt(s2)
    z0 = rng.standard_normal(n_syn)
    z1 = rng.standard_normal(n_syn)
    g1 = sg * z0
    g2 = sg * (rho_g * z0 + math.sqrt(1.0 - rho_g * rho_g) * z1)
    y1 = np.exp(g1 - 0.5 * s2)
    y2 = np.exp(g2 - 0.5 * s2)

    # Conditional Cox-Levy draws on the exact discrete jump grids (1g + grp)
    ev_true = evaluate_cox_levy_lognormal_pdf(
        jump,
        lambda_rnd=lam_true,
        f_1g=f_1g_true,
        alpha_grp=alpha_grp_true,
        w_star_grp=w_star_true,
        sigma_lss_sq=sigma_lss_sq_true,
        n_fft=2048,
    )
    x_grid = ev_true.x_grid
    xk = x_grid[1:]
    nu_unit = discrete_tempered_group_jump_weights(jump.dw, 2048, alpha_grp_true, w_star_true)
    nu_k = nu_unit[1:]
    rate_grp_unit = float(np.sum(nu_k))
    p_grp_jump = nu_k / rate_grp_unit

    n_bar_1g = (f_1g_true * lam_true) / jump.mean_w
    n_bar_grp = (1.0 - f_1g_true) * lam_true * rate_grp_unit

    def _draw_compound_poisson(y_field: FloatArray) -> FloatArray:
        n1 = rng.poisson(n_bar_1g * y_field)
        ng = rng.poisson(n_bar_grp * y_field)
        tot_1 = int(np.sum(n1))
        tot_g = int(np.sum(ng))
        w1 = rng.choice(jump.w_grid, size=tot_1, p=jump.p_1g_pmf)
        wg = rng.choice(xk, size=tot_g, p=p_grp_jump)
        out = np.zeros(y_field.size, dtype=np.float64)
        idx1 = np.repeat(np.arange(y_field.size), n1)
        idxg = np.repeat(np.arange(y_field.size), ng)
        np.add.at(out, idx1, w1)
        np.add.at(out, idxg, wg)
        return out

    lam_1 = _draw_compound_poisson(y1)
    lam_2 = _draw_compound_poisson(y2)

    sample = RandomSkySightlineSample(
        lambda_cut=20.0,
        z_min=0.38,
        z_max=0.50,
        z_rnd=z_rnd,
        lambda_rnd=lam_1,
        lambda_rnd_pair=lam_2,
    )
    cal_cfg = RandomSkyCalibrationConfig(
        lss=exppl_cfg,
        n_fft=2048,
        use_z_mixing=False,
        maxiter=220,
    )
    res = calibrate_random_sky_cox_levy(sample, jump, cal_cfg)

    assert res.extrapolation_mode == "cosmology_free_exppl"
    assert res.b_bar_lambda is None
    assert math.isclose(res.sigma_lss_sq, sigma_lss_sq_true, rel_tol=0.15)
    assert math.isclose(res.var_grp, ev_true.var_grp, rel_tol=0.10)
    assert res.ks_stat < 0.015
    assert math.isclose(res.tail_prob_ge15_model, res.tail_prob_ge15_obs, rel_tol=0.12, abs_tol=0.005)

    # Verify Step 1 -> Step 2 zero-remapping handoff dict
    handoff = res.to_sightline_kernel_config_dict()
    assert set(handoff.keys()) == {
        "kernel_type",
        "alpha_grp",
        "w_star_grp",
        "f_1g",
        "sigma_lss_sq",
        "p_1g_grid",
        "p_1g_weights",
        "w_min_grp",
        "w_max_grp",
    }
    assert handoff["kernel_type"] == "cox_levy_lognormal"
    assert handoff["alpha_grp"] == res.alpha_grp
    assert handoff["w_star_grp"] == res.w_star_grp
    assert handoff["f_1g"] == res.f_1g
    assert handoff["sigma_lss_sq"] == res.sigma_lss_sq
    assert handoff["w_min_grp"] == 0.0
    assert handoff["w_max_grp"] is None
    assert len(handoff["p_1g_grid"]) == jump.w_grid.size
    assert math.isclose(sum(handoff["p_1g_weights"]), 1.0, abs_tol=1e-13)
    assert res.to_sightline_kernel_config_dict(w_max_grp=20.0)["w_max_grp"] == 20.0

    # Verify direct Step 1 -> Step 2 handoff with zero manual remapping and single jump builder
    from redmapper_selfunc.selection import random_sky_calibration as rsc_mod
    from redmapper_selfunc.selection import sightline_distributions as sd_mod

    assert sd_mod.discrete_tempered_group_jump_weights is rsc_mod.discrete_tempered_group_jump_weights

    step2_cfg = res.to_sightline_kernel_config()
    step2_parsed = sd_mod.parse_sightline_distribution_config(res.to_sightline_kernel_config_dict())
    assert step2_cfg == step2_parsed

    step2_res = sd_mod.evaluate_sightline_distribution(
        mu_2h=res.lambda_rnd,
        config=step2_cfg,
        d_lambda=jump.dw,
    )
    step1_var_tot = res.var_1g + res.var_grp + res.var_lss
    assert step2_res.mean == pytest.approx(res.lambda_rnd, rel=1e-10)
    assert step2_res.variance == pytest.approx(step1_var_tot, rel=1e-4)
    assert float(step2_res.exceedance_at(15.0)) == pytest.approx(res.tail_prob_ge15_model, abs=2e-3)

    # Rank-truncated percolation handoff (w_max_grp=20.0) reduces variance cleanly
    step2_trunc = sd_mod.evaluate_sightline_distribution(
        mu_2h=res.lambda_rnd,
        config=res.to_sightline_kernel_config(w_max_grp=20.0),
        d_lambda=jump.dw,
    )
    assert step2_trunc.mean == pytest.approx(res.lambda_rnd, rel=1e-10)
    assert step2_trunc.variance < step2_res.variance

    # Also verify 2-parameter variance-locked mode succeeds cleanly
    res_lock = calibrate_random_sky_cox_levy(
        sample,
        jump,
        RandomSkyCalibrationConfig(lss=exppl_cfg, n_fft=2048, use_z_mixing=False, lock_variance=True, maxiter=160),
    )
    assert res_lock.ks_stat < 0.015
    assert math.isclose(res_lock.var_grp, ev_true.var_grp, rel_tol=0.10)


def test_layer3_acyclic_imports_only(repo_root: Path) -> None:
    mod_path = repo_root / "src/redmapper_selfunc/selection/random_sky_calibration.py"
    tree = ast.parse(mod_path.read_text())
    forbidden = (
        "redmapper_selfunc.richness_field",
        "redmapper_selfunc.drivers",
        "redmapper_selfunc.validation",
        "camb",
        "clenspy",
        "cKDTree",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert bad not in alias.name, f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden:
                assert bad not in mod, f"Forbidden import-from {mod}"
            for alias in node.names:
                assert alias.name != "cKDTree", "Forbidden cKDTree import"
