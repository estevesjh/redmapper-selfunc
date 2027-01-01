"""Unit tests for Layer 2 unified 3D spatial correlation models (xi_ll and xi_cl)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from pydantic import TypeAdapter, ValidationError

import redmapper_selfunc.kernels.correlation_models as corr_mod
from redmapper_selfunc.cosmology.background import (
    cosmology_bundle_from_astropy,
    get_cosmology_bundle,
)
from redmapper_selfunc.kernels.correlation_models import (
    CosmologyDependentCorrelationConfig,
    ExpPLCorrelationConfig,
    LineOfSightWindowConfig,
    MeasuredRichnessBiasConfig,
    PowerLawRichnessBiasConfig,
    RichnessBiasConfig,
    SpatialCorrelationModelConfig,
    TwoCompEmpiricalCorrelationConfig,
    _double_disc_transverse_convolution,
    _single_disc_transverse_convolution,
    comoving_virial_exclusion_radius_hiMpc,
    evaluate_excluded_sphere_fraction,
    evaluate_los_pair_window,
    evaluate_los_single_window,
    evaluate_richness_bias,
    evaluate_xi_3d_hiMpc,
    evaluate_xi_cluster_lambda_2h,
    evaluate_xi_lambda_lambda_lss,
    fit_exppl_from_xi_lambda_lambda,
    fit_satellite_scale_radius_from_inner_xi_cl,
    fit_shared_richness_bias_from_correlations,
    predict_mean_sightline_richness,
    truncated_nfw_projected_profile,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig

# ---------------------------------------------------------------------------
# 1. Strict blind schema validation (extra="forbid" & discriminated unions)
# ---------------------------------------------------------------------------


def test_extra_forbid_on_all_correlation_configs() -> None:
    """All correlation, LOS-window, and bias configs must forbid unknown/truth keys."""
    with pytest.raises(ValidationError):
        LineOfSightWindowConfig.model_validate({"sigma_pi_1w_hiMpc": 60.0, "true_sigma_z": 0.01})

    with pytest.raises(ValidationError):
        MeasuredRichnessBiasConfig.model_validate({"b_bar_lambda": 1.6, "M_true": 1e14})

    with pytest.raises(ValidationError):
        PowerLawRichnessBiasConfig.model_validate({"b_piv": 1.6, "gamma_z": 0.5, "true_bias": 1.7})

    with pytest.raises(ValidationError):
        CosmologyDependentCorrelationConfig.model_validate({"true_halo_mass": 2e14})

    with pytest.raises(ValidationError):
        ExpPLCorrelationConfig.model_validate({"amplitude": 0.4, "mock_label": "buzzard"})

    with pytest.raises(ValidationError):
        TwoCompEmpiricalCorrelationConfig.model_validate({"amplitude_2h": 0.4, "true_1h": 1.2})


def test_los_window_and_discriminated_union_validation() -> None:
    """Validate LOS window constraints and discriminated Pydantic unions."""
    with pytest.raises(ValidationError):
        LineOfSightWindowConfig(window_type="gaussian", sigma_pi_1w_hiMpc=60.0, f_wing=0.2)

    with pytest.raises(ValidationError):
        LineOfSightWindowConfig(
            window_type="two_gaussian",
            sigma_core_1w_hiMpc=100.0,
            sigma_wing_1w_hiMpc=50.0,
            f_wing=0.3,
        )

    with pytest.raises(ValidationError):
        ExpPLCorrelationConfig(amplitude=0.5, gamma=3.1)

    bias_adapter = TypeAdapter(RichnessBiasConfig)
    b_meas = bias_adapter.validate_python({"source": "measured", "b_bar_lambda": 1.75})
    b_pl = bias_adapter.validate_python(
        {"source": "power_law", "b_piv": 1.5, "gamma_z": 0.8, "z_piv": 0.45}
    )
    assert isinstance(b_meas, MeasuredRichnessBiasConfig)
    assert isinstance(b_pl, PowerLawRichnessBiasConfig)

    corr_adapter = TypeAdapter(SpatialCorrelationModelConfig)
    m_cosmo = corr_adapter.validate_python({"mode": "cosmology_dependent", "power_spectrum": "linear"})
    m_exp = corr_adapter.validate_python({"mode": "cosmology_free_exppl", "amplitude": 0.42})
    m_two = corr_adapter.validate_python(
        {"mode": "cosmology_free_twocomp", "amplitude_2h": 0.42, "amplitude_1h": 2.0}
    )
    assert isinstance(m_cosmo, CosmologyDependentCorrelationConfig)
    assert isinstance(m_exp, ExpPLCorrelationConfig)
    assert isinstance(m_two, TwoCompEmpiricalCorrelationConfig)


# ---------------------------------------------------------------------------
# 2. Line-of-sight window & transverse disc-operator mathematical identities
# ---------------------------------------------------------------------------


def test_los_windows_normalization_variance_and_exact_self_convolution() -> None:
    """Pair window [w_z * w_z] must exactly match numerical self-convolution of w_z."""
    pi_grid = np.linspace(-1200.0, 1200.0, 12001, dtype=np.float64)
    dpi = float(pi_grid[1] - pi_grid[0])

    win_1g = LineOfSightWindowConfig.gaussian(sigma_pi_1w_hiMpc=60.0)
    win_2g = LineOfSightWindowConfig.two_gaussian(
        sigma_core_1w_hiMpc=32.0,
        sigma_wing_1w_hiMpc=110.0,
        f_wing=0.32,
    )

    # Verify exact 3-Gaussian self-convolution components for two_gaussian
    comps_pair = win_2g.components(single_sightline=False)
    assert len(comps_pair) == 3
    assert np.isclose(sum(w for w, _ in comps_pair), 1.0, rtol=1e-14)
    assert np.isclose(comps_pair[0][0], (1.0 - 0.32) ** 2, rtol=1e-14)
    assert np.isclose(comps_pair[1][0], 2.0 * 0.32 * (1.0 - 0.32), rtol=1e-14)
    assert np.isclose(comps_pair[2][0], 0.32 ** 2, rtol=1e-14)
    assert np.isclose(comps_pair[0][1], np.sqrt(2.0) * 32.0, rtol=1e-14)
    assert np.isclose(comps_pair[1][1], np.hypot(32.0, 110.0), rtol=1e-14)
    assert np.isclose(comps_pair[2][1], np.sqrt(2.0) * 110.0, rtol=1e-14)

    for win in (win_1g, win_2g):
        w_single = evaluate_los_single_window(pi_grid, win)
        w_pair = evaluate_los_pair_window(pi_grid, win)
        assert np.isclose(np.trapezoid(w_single, pi_grid), 1.0, rtol=1e-6)
        assert np.isclose(np.trapezoid(w_pair, pi_grid), 1.0, rtol=1e-6)
        var_single = float(np.trapezoid((pi_grid ** 2) * w_single, pi_grid))
        var_pair = float(np.trapezoid((pi_grid ** 2) * w_pair, pi_grid))
        assert np.isclose(var_pair, 2.0 * var_single, rtol=1e-6)

        # Direct numerical self-convolution (w_z * w_z)(pi) must match analytic pair window
        w_conv = np.convolve(w_single, w_single, mode="same") * dpi
        core_mask = np.abs(pi_grid) <= 500.0
        assert np.allclose(w_conv[core_mask], w_pair[core_mask], rtol=1e-5, atol=1e-8)


def test_transverse_window_unit_identity_and_excluded_sphere_fraction() -> None:
    """Unit 3D field must convolve to 1.0000 for both single-disc and double-disc operators."""
    pi_nodes = np.array([0.0, 1.5, 10.0], dtype=np.float64)
    R_ap = 1.05

    def ones_fn(r: np.ndarray) -> np.ndarray:
        return np.ones_like(r, dtype=np.float64)

    for r_sep in (0.0, 0.45, 1.05, 2.60):
        s_val = _single_disc_transverse_convolution(r_sep, pi_nodes, R_ap, 0.0, ones_fn)
        d_val = _double_disc_transverse_convolution(r_sep, pi_nodes, R_ap, 0.0, ones_fn)
        assert np.allclose(s_val, 1.0, rtol=1e-6, atol=1e-6)
        assert np.allclose(d_val, 1.0, rtol=1e-5, atol=1e-5)

    win = LineOfSightWindowConfig.gaussian(sigma_pi_1w_hiMpc=58.0)
    i_ex_zero = evaluate_excluded_sphere_fraction(0.0, 0.0, R_ap, 0.0, win)
    assert float(i_ex_zero) == 0.0

    r_arr = np.array([0.0, 0.8, 1.8, 3.0], dtype=np.float64)
    i_ex = evaluate_excluded_sphere_fraction(r_arr, 0.0, R_ap, 1.25, win)
    assert 0.0 < i_ex[1] < i_ex[0] < 1.0
    assert i_ex[2] > 0.0
    assert i_ex[3] == 0.0  # R = 3.0 > R_ap + R_excl = 2.30


# ---------------------------------------------------------------------------
# 3. Cosmology-dependent CLensPy backend (nonlinear/linear, Astropy, bias, exclusion)
# ---------------------------------------------------------------------------


def test_cosmology_dependent_astropy_nl_vs_lin_exclusion_and_bias() -> None:
    """Test custom FlatLambdaCDM, nonlinear vs linear P(k), halo exclusion, and both bias modes."""
    planck_cosmo = FlatLambdaCDM(H0=67.4, Om0=0.315, Ob0=0.049)
    bundle = cosmology_bundle_from_astropy(planck_cosmo, sigma_8=0.811, n_s=0.965)
    assert np.isclose(bundle.h, 0.674, rtol=1e-6)
    assert np.isclose(bundle.config.Omega_m0, 0.315, rtol=1e-6)

    # Nonlinear vs linear 3D matter correlation via CLensPy
    r_test = np.array([0.5, 2.0, 20.0], dtype=np.float64)
    xi_nl_3d = bundle.xi_mm_3d_hiMpc(r_test, 0.35, power_spectrum="nonlinear")
    xi_lin_3d = bundle.xi_mm_3d_hiMpc(r_test, 0.35, power_spectrum="linear")
    assert xi_nl_3d.shape == (3,)
    assert xi_nl_3d[0] > 3.0 * xi_lin_3d[0]  # strong nonlinear enhancement at 0.5 h^-1 Mpc
    assert np.isclose(xi_nl_3d[2], xi_lin_3d[2], rtol=0.15)  # agrees on linear 20 h^-1 Mpc scale

    win = LineOfSightWindowConfig.gaussian(sigma_pi_1w_hiMpc=60.0)
    bias_meas = MeasuredRichnessBiasConfig(b_bar_lambda=1.60)
    cfg_nl = CosmologyDependentCorrelationConfig.from_astropy(
        planck_cosmo,
        sigma_8=0.811,
        n_s=0.965,
        power_spectrum="nonlinear",
        richness_bias=bias_meas,
        exclusion_mass_hiMsun=1.0e13,
        los_window=win,
    )
    cfg_lin = CosmologyDependentCorrelationConfig.from_astropy(
        planck_cosmo,
        sigma_8=0.811,
        n_s=0.965,
        power_spectrum="linear",
        richness_bias=bias_meas,
        exclusion_mass_hiMsun=1.0e13,
        los_window=win,
    )
    assert "fiducial" in cfg_nl.cosmology_note.lower()

    R_ap = 0.95
    z_eff = 0.35
    M_host = 2.0e14

    # Halo exclusion must remove inner double-counting for both xi_ll and xi_cl
    xi_ll_excl = float(evaluate_xi_lambda_lambda_lss(0.0, 0.0, R_ap, z_eff, cfg_nl, cosmo_bundle=bundle))
    xi_ll_noex = float(
        evaluate_xi_lambda_lambda_lss(0.0, 0.0, R_ap, z_eff, cfg_nl, R_excl_hiMpc=0.0, cosmo_bundle=bundle)
    )
    assert 0.0 < xi_ll_excl < xi_ll_noex

    xi_cl_excl = float(
        evaluate_xi_cluster_lambda_2h(0.0, 0.0, R_ap, z_eff, cfg_nl, M_200m_hiMsun=M_host, cosmo_bundle=bundle)
    )
    xi_cl_noex = float(
        evaluate_xi_cluster_lambda_2h(
            0.0, 0.0, R_ap, z_eff, cfg_nl, M_200m_hiMsun=M_host, R_excl_hiMpc=0.0, cosmo_bundle=bundle
        )
    )
    xi_cl_cav = float(
        evaluate_xi_cluster_lambda_2h(
            0.0,
            0.0,
            R_ap,
            z_eff,
            cfg_nl,
            M_200m_hiMsun=M_host,
            subtract_exclusion_cavity=True,
            cosmo_bundle=bundle,
        )
    )
    assert 0.0 < xi_cl_excl < xi_cl_noex
    assert xi_cl_cav < xi_cl_excl

    # Nonlinear vs linear observable check at small vs large separation
    R_prof = np.array([0.0, 3.0, 15.0], dtype=np.float64)
    xi_ll_nl = evaluate_xi_lambda_lambda_lss(R_prof, 0.0, R_ap, z_eff, cfg_nl, cosmo_bundle=bundle)
    xi_ll_lin = evaluate_xi_lambda_lambda_lss(R_prof, 0.0, R_ap, z_eff, cfg_lin, cosmo_bundle=bundle)
    assert xi_ll_nl.shape == (3,)
    assert xi_ll_nl[0] > xi_ll_lin[0] > 0.0
    assert xi_ll_nl[0] > xi_ll_nl[1] > xi_ll_nl[2] > 0.0

    # Power-law richness bias b_bar_lambda(z) scaling check
    bias_pl = PowerLawRichnessBiasConfig(b_piv=1.60, gamma_z=1.20, z_piv=0.45)
    b_at_z = float(evaluate_richness_bias(z_eff, bias_pl))
    expected_ratio = b_at_z / 1.60
    cfg_pl = cfg_nl.model_copy(update={"richness_bias": bias_pl})

    xi_ll_pl = float(evaluate_xi_lambda_lambda_lss(3.0, 0.0, R_ap, z_eff, cfg_pl, cosmo_bundle=bundle))
    xi_cl_pl = float(
        evaluate_xi_cluster_lambda_2h(3.0, 0.0, R_ap, z_eff, cfg_pl, M_200m_hiMsun=M_host, cosmo_bundle=bundle)
    )
    xi_cl_m = float(
        evaluate_xi_cluster_lambda_2h(3.0, 0.0, R_ap, z_eff, cfg_nl, M_200m_hiMsun=M_host, cosmo_bundle=bundle)
    )
    assert np.isclose(xi_ll_pl / xi_ll_nl[1], expected_ratio ** 2, rtol=1e-10)
    assert np.isclose(xi_cl_pl / xi_cl_m, expected_ratio, rtol=1e-10)

    # Mean sightline richness prediction mu_2h = lambda_rnd * [1 + xi_cl(0, 0)]
    pred = predict_mean_sightline_richness(
        lambda_rnd=4.5,
        R_cut_hiMpc=R_ap,
        z_eff=z_eff,
        model_cfg=cfg_nl,
        M_200m_hiMsun=M_host,
        cosmo_bundle=bundle,
    )
    assert np.isclose(pred.mu_2h, 4.5 * (1.0 + xi_cl_excl), rtol=1e-12)
    assert pred.mode == "cosmology_dependent"
    assert "fiducial" in pred.cosmology_note.lower()


# ---------------------------------------------------------------------------
# 4. Cosmology-free ExpPL & TwoComp: outer-ring transfer & exact 0.0000 drift
# ---------------------------------------------------------------------------


def test_cosmology_free_exppl_and_twocomp_zero_cosmology_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """ExpPL and TwoComp must make zero CLensPy calls and exhibit exact 0.0000 cosmology drift."""
    win_2g = LineOfSightWindowConfig.two_gaussian(
        sigma_core_1w_hiMpc=32.0,
        sigma_wing_1w_hiMpc=105.0,
        f_wing=0.35,
    )
    exppl_cfg = ExpPLCorrelationConfig(
        amplitude=0.35,
        gamma=1.62,
        r_0_hiMpc=10.0,
        r_cut_hiMpc=60.0,
        los_window=win_2g,
    )
    twocomp_cfg = TwoCompEmpiricalCorrelationConfig(
        amplitude_2h=0.35,
        amplitude_1h=18.0,
        r_1h_hiMpc=0.45,
        gamma=1.62,
        r_0_hiMpc=10.0,
        r_cut_hiMpc=60.0,
        los_window=win_2g,
    )

    # Pre-build two radically different CosmologyBundles BEFORE blocking CLensPy calls
    cosmo_low = get_cosmology_bundle(
        CosmologyConfig(H0=65.0, Omega_m0=0.25, Omega_b0=0.045, sigma_8=0.72, n_s=0.94)
    )
    cosmo_high = get_cosmology_bundle(
        CosmologyConfig(H0=74.0, Omega_m0=0.35, Omega_b0=0.052, sigma_8=0.90, n_s=0.99)
    )

    # Hard-block any attempt by cosmology-free paths to invoke CLensPy cosmology builders
    def _forbid_cosmo(*args: object, **kwargs: object) -> None:
        raise AssertionError("Cosmology-free backend must never call CLensPy cosmology builders.")

    monkeypatch.setattr(corr_mod, "get_cosmology_bundle", _forbid_cosmo)
    monkeypatch.setattr(corr_mod, "cosmology_bundle_from_astropy", _forbid_cosmo)

    R_cut = 1.05
    z_eff = 0.42
    r_ex = float(comoving_virial_exclusion_radius_hiMpc(30.0))
    ring_bounds = (2.0 * R_cut, 3.0 * R_cut)
    R_grid = np.array([0.0, 0.5, 2.5, 8.0], dtype=np.float64)
    pi_grid = np.array([0.0, 0.0, 0.0, 40.0], dtype=np.float64)

    # TwoComp isolates pure 2-halo tail identically to ExpPL, while separating 1h Plummer core
    xi_ll_exp_lo = evaluate_xi_lambda_lambda_lss(R_grid, pi_grid, R_cut, z_eff, exppl_cfg, cosmo_bundle=cosmo_low)
    xi_ll_exp_hi = evaluate_xi_lambda_lambda_lss(R_grid, pi_grid, R_cut, z_eff, exppl_cfg, cosmo_bundle=cosmo_high)
    assert np.array_equal(xi_ll_exp_lo, xi_ll_exp_hi)  # exact 0.0000 drift

    xi_ll_2c_2h_lo = evaluate_xi_lambda_lambda_lss(
        R_grid, pi_grid, R_cut, z_eff, twocomp_cfg, component="two_halo", cosmo_bundle=cosmo_low
    )
    xi_ll_2c_2h_hi = evaluate_xi_lambda_lambda_lss(
        R_grid, pi_grid, R_cut, z_eff, twocomp_cfg, component="two_halo", cosmo_bundle=cosmo_high
    )
    xi_ll_2c_tot = evaluate_xi_lambda_lambda_lss(
        R_grid, pi_grid, R_cut, z_eff, twocomp_cfg, component="total", cosmo_bundle=cosmo_low
    )
    assert np.array_equal(xi_ll_2c_2h_lo, xi_ll_2c_2h_hi)  # exact 0.0000 drift
    assert np.allclose(xi_ll_2c_2h_lo, xi_ll_exp_lo, rtol=1e-12, atol=1e-12)
    assert xi_ll_2c_tot[0] > xi_ll_2c_2h_lo[0]  # Plummer 1h core adds small-scale power

    # Direct 3D check of Plummer 1h vs ExpPL 2h decomposition
    r_3d = np.array([0.2, 1.0, 10.0], dtype=np.float64)
    assert np.allclose(
        evaluate_xi_3d_hiMpc(r_3d, z_eff, twocomp_cfg, component="total"),
        evaluate_xi_3d_hiMpc(r_3d, z_eff, twocomp_cfg, component="one_halo")
        + evaluate_xi_3d_hiMpc(r_3d, z_eff, twocomp_cfg, component="two_halo"),
        rtol=1e-14,
    )

    # Cluster-richness cross-correlation & outer-ring [2, 3] R_lambda inward transfer
    xi_cl_exp_lo = evaluate_xi_cluster_lambda_2h(
        R_grid, pi_grid, R_cut, z_eff, exppl_cfg, R_excl_hiMpc=r_ex, cosmo_bundle=cosmo_low
    )
    xi_cl_exp_hi = evaluate_xi_cluster_lambda_2h(
        R_grid, pi_grid, R_cut, z_eff, exppl_cfg, R_excl_hiMpc=r_ex, cosmo_bundle=cosmo_high
    )
    xi_cl_2c_lo = evaluate_xi_cluster_lambda_2h(
        R_grid, pi_grid, R_cut, z_eff, twocomp_cfg, R_excl_hiMpc=r_ex, cosmo_bundle=cosmo_low
    )
    assert np.array_equal(xi_cl_exp_lo, xi_cl_exp_hi)  # exact 0.0000 drift
    assert np.allclose(xi_cl_2c_lo, xi_cl_exp_lo, rtol=1e-12, atol=1e-12)

    pred_exp_lo = predict_mean_sightline_richness(
        lambda_rnd=4.45,
        R_cut_hiMpc=R_cut,
        z_eff=z_eff,
        model_cfg=exppl_cfg,
        R_excl_hiMpc=r_ex,
        xi_ring_obs=0.42,
        R_ring_hiMpc=ring_bounds,
        include_exclusion_cavity=True,
        cosmo_bundle=cosmo_low,
    )
    pred_exp_hi = predict_mean_sightline_richness(
        lambda_rnd=4.45,
        R_cut_hiMpc=R_cut,
        z_eff=z_eff,
        model_cfg=exppl_cfg,
        R_excl_hiMpc=r_ex,
        xi_ring_obs=0.42,
        R_ring_hiMpc=ring_bounds,
        include_exclusion_cavity=True,
        cosmo_bundle=cosmo_high,
    )
    pred_2c = predict_mean_sightline_richness(
        lambda_rnd=4.45,
        R_cut_hiMpc=R_cut,
        z_eff=z_eff,
        model_cfg=twocomp_cfg,
        R_excl_hiMpc=r_ex,
        xi_ring_obs=0.42,
        R_ring_hiMpc=ring_bounds,
        include_exclusion_cavity=True,
        cosmo_bundle=cosmo_high,
    )
    assert pred_exp_lo.mu_2h == pred_exp_hi.mu_2h  # exact 0.0000 drift
    assert pred_exp_lo.transfer_ratio == pred_exp_hi.transfer_ratio
    assert pred_exp_lo.transfer_ratio is not None and 1.0 < pred_exp_lo.transfer_ratio < 3.0
    assert np.isclose(pred_2c.mu_2h, pred_exp_lo.mu_2h, rtol=1e-12)
    assert pred_exp_lo.mu_2h > 4.45

    # Amplitude invariance under outer-ring inward transfer
    exppl_scaled = exppl_cfg.model_copy(update={"amplitude": 2.75 * exppl_cfg.amplitude})
    pred_scaled = predict_mean_sightline_richness(
        lambda_rnd=4.45,
        R_cut_hiMpc=R_cut,
        z_eff=z_eff,
        model_cfg=exppl_scaled,
        R_excl_hiMpc=r_ex,
        xi_ring_obs=0.42,
        R_ring_hiMpc=ring_bounds,
        include_exclusion_cavity=True,
    )
    assert np.isclose(pred_scaled.transfer_ratio or 0.0, pred_exp_lo.transfer_ratio or 0.0, rtol=1e-12)
    assert np.isclose(pred_scaled.mu_2h, pred_exp_lo.mu_2h, rtol=1e-12)


# ---------------------------------------------------------------------------
# 5. Joint fit recovering known shared richness bias b_bar_lambda
# ---------------------------------------------------------------------------


def test_fit_shared_richness_bias_recovers_truth_joint_and_single() -> None:
    """Joint and single-observable fits must recover exact known b_bar_lambda."""
    b_true = 1.85
    z_eff = 0.40
    R_ap = 1.00
    M_host = 2.2e14

    cosmo_cfg = CosmologyConfig(H0=70.0, Omega_m0=0.286, Omega_b0=0.050, sigma_8=0.80, n_s=0.96)
    bundle = get_cosmology_bundle(cosmo_cfg)
    true_cfg = CosmologyDependentCorrelationConfig(
        cosmology=cosmo_cfg,
        power_spectrum="nonlinear",
        richness_bias=MeasuredRichnessBiasConfig(b_bar_lambda=b_true),
        los_window=LineOfSightWindowConfig.gaussian(sigma_pi_1w_hiMpc=60.0),
    )

    R_ll = np.array([2.6, 4.0, 6.5, 10.0, 15.0], dtype=np.float64)
    pi_ll = np.zeros_like(R_ll)
    xi_ll_true = evaluate_xi_lambda_lambda_lss(R_ll, pi_ll, R_ap, z_eff, true_cfg, cosmo_bundle=bundle)
    err_ll = 0.05 * xi_ll_true

    R_cl = np.array([2.5, 4.5, 8.0, 14.0], dtype=np.float64)
    pi_cl = np.zeros_like(R_cl)
    xi_cl_true = evaluate_xi_cluster_lambda_2h(
        R_cl, pi_cl, R_ap, z_eff, true_cfg, M_200m_hiMsun=M_host, cosmo_bundle=bundle
    )
    err_cl = 0.05 * xi_cl_true

    # Initial guess intentionally far from b_true
    init_cfg = true_cfg.model_copy(
        update={"richness_bias": MeasuredRichnessBiasConfig(b_bar_lambda=0.90)}
    )

    fit_joint = fit_shared_richness_bias_from_correlations(
        z_eff=z_eff,
        R_ap_hiMpc=R_ap,
        model_cfg=init_cfg,
        xi_ll_R_hiMpc=R_ll,
        xi_ll_pi_hiMpc=pi_ll,
        xi_ll_obs=xi_ll_true,
        xi_ll_err=err_ll,
        xi_cl_R_hiMpc=R_cl,
        xi_cl_pi_hiMpc=pi_cl,
        xi_cl_obs=xi_cl_true,
        xi_cl_err=err_cl,
        M_200m_hiMsun=M_host,
        cosmo_bundle=bundle,
    )
    fit_ll_only = fit_shared_richness_bias_from_correlations(
        z_eff=z_eff,
        R_ap_hiMpc=R_ap,
        model_cfg=init_cfg,
        xi_ll_R_hiMpc=R_ll,
        xi_ll_pi_hiMpc=pi_ll,
        xi_ll_obs=xi_ll_true,
        xi_ll_err=err_ll,
        cosmo_bundle=bundle,
    )
    fit_cl_only = fit_shared_richness_bias_from_correlations(
        z_eff=z_eff,
        R_ap_hiMpc=R_ap,
        model_cfg=init_cfg,
        xi_cl_R_hiMpc=R_cl,
        xi_cl_pi_hiMpc=pi_cl,
        xi_cl_obs=xi_cl_true,
        xi_cl_err=err_cl,
        M_200m_hiMsun=M_host,
        cosmo_bundle=bundle,
    )

    assert np.isclose(fit_joint.b_bar_lambda, b_true, rtol=1e-10)
    assert np.isclose(fit_ll_only.b_bar_lambda, b_true, rtol=1e-10)
    assert np.isclose(fit_cl_only.b_bar_lambda, b_true, rtol=1e-10)
    assert fit_joint.chi2 < 1e-20
    assert fit_joint.ndof == len(R_ll) + len(R_cl) - 1
    assert fit_joint.used_xi_lambda_lambda and fit_joint.used_xi_cluster_lambda
    assert fit_joint.b_bar_lambda_err < fit_ll_only.b_bar_lambda_err
    assert fit_joint.b_bar_lambda_err < fit_cl_only.b_bar_lambda_err
    assert isinstance(fit_joint.bias_config, MeasuredRichnessBiasConfig)
    assert np.isclose(fit_joint.bias_config.b_bar_lambda, b_true, rtol=1e-10)

    # Seeded noisy recovery within 3 sigma
    rng = np.random.default_rng(20270101)
    fit_noisy = fit_shared_richness_bias_from_correlations(
        z_eff=z_eff,
        R_ap_hiMpc=R_ap,
        model_cfg=init_cfg,
        xi_ll_R_hiMpc=R_ll,
        xi_ll_pi_hiMpc=pi_ll,
        xi_ll_obs=xi_ll_true + rng.normal(0.0, err_ll),
        xi_ll_err=err_ll,
        xi_cl_R_hiMpc=R_cl,
        xi_cl_pi_hiMpc=pi_cl,
        xi_cl_obs=xi_cl_true + rng.normal(0.0, err_cl),
        xi_cl_err=err_cl,
        M_200m_hiMsun=M_host,
        cosmo_bundle=bundle,
    )
    assert abs(fit_noisy.b_bar_lambda - b_true) < 3.0 * fit_noisy.b_bar_lambda_err


# ---------------------------------------------------------------------------
# 6. Strictly blind calibration fitters (ExpPL from xi_ll & r_s from inner xi_cl)
# ---------------------------------------------------------------------------


def test_fit_exppl_from_xi_lambda_lambda_recovers_truth_blindly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind ExpPL fitter must recover (amplitude, gamma) from disjoint pairs with zero CLensPy calls."""
    def _forbid_cosmo(*args: object, **kwargs: object) -> None:
        raise AssertionError("fit_exppl_from_xi_lambda_lambda must never call CLensPy.")

    monkeypatch.setattr(corr_mod, "get_cosmology_bundle", _forbid_cosmo)
    monkeypatch.setattr(corr_mod, "cosmology_bundle_from_astropy", _forbid_cosmo)

    win_2g = LineOfSightWindowConfig.two_gaussian(
        sigma_core_1w_hiMpc=32.0,
        sigma_wing_1w_hiMpc=105.0,
        f_wing=0.30,
    )
    true_cfg = ExpPLCorrelationConfig(
        amplitude=0.42,
        gamma=1.65,
        r_0_hiMpc=10.0,
        r_cut_hiMpc=60.0,
        los_window=win_2g,
    )
    R_ap = 1.00
    z_eff = 0.40
    # Include two overlapping bins (R <= 2 R_ap) with extreme contamination that MUST be ignored
    R_all = np.array([0.8, 1.8, 2.5, 3.5, 5.0, 7.5, 11.0, 16.0, 24.0], dtype=np.float64)
    xi_all = evaluate_xi_lambda_lambda_lss(R_all, np.zeros_like(R_all), R_ap, z_eff, true_cfg)
    xi_all[:2] += 50.0  # artificial two-disc shot-noise contamination inside 2 R_ap
    err_all = 0.03 * np.maximum(xi_all, 1e-4)

    fitted = fit_exppl_from_xi_lambda_lambda(
        R_all, xi_all, err_all, R_ap, z_eff, win_2g, r_0_hiMpc=10.0, r_cut_hiMpc=60.0
    )
    assert isinstance(fitted, ExpPLCorrelationConfig)
    assert np.isclose(fitted.amplitude, true_cfg.amplitude, rtol=1e-5)
    assert np.isclose(fitted.gamma, true_cfg.gamma, rtol=1e-5)
    assert fitted.r_0_hiMpc == 10.0 and fitted.r_cut_hiMpc == 60.0

    # Seeded noisy recovery
    rng = np.random.default_rng(20270102)
    xi_disjoint = evaluate_xi_lambda_lambda_lss(R_all[2:], np.zeros(len(R_all) - 2), R_ap, z_eff, true_cfg)
    err_disjoint = 0.02 * xi_disjoint
    fitted_noisy = fit_exppl_from_xi_lambda_lambda(
        R_all[2:],
        xi_disjoint + rng.normal(0.0, err_disjoint),
        err_disjoint,
        R_ap,
        z_eff,
        win_2g,
    )
    assert np.isclose(fitted_noisy.amplitude, true_cfg.amplitude, rtol=0.08)
    assert np.isclose(fitted_noisy.gamma, true_cfg.gamma, rtol=0.05)

    with pytest.raises(ValueError):
        fit_exppl_from_xi_lambda_lambda(
            np.array([0.5, 1.5, 2.5], dtype=np.float64),
            np.array([1.0, 0.5, 0.2], dtype=np.float64),
            np.array([0.1, 0.1, 0.1], dtype=np.float64),
            R_ap_hiMpc=1.0,
            z_eff=z_eff,
            los_window=win_2g,
        )


def test_fit_satellite_scale_radius_from_inner_xi_cl_recovers_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind 3D-truncated NFW fitter must recover physical r_s and amp_1h with zero halo masses."""
    def _forbid_cosmo(*args: object, **kwargs: object) -> None:
        raise AssertionError("fit_satellite_scale_radius_from_inner_xi_cl must never call CLensPy.")

    monkeypatch.setattr(corr_mod, "get_cosmology_bundle", _forbid_cosmo)
    monkeypatch.setattr(corr_mod, "cosmology_bundle_from_astropy", _forbid_cosmo)

    # Check continuity through x = 1 and exact zero beyond r_trunc
    r_chk = np.array([0.05, 0.21999, 0.22, 0.22001, 0.60, 1.40, 1.80], dtype=np.float64)
    prof = truncated_nfw_projected_profile(r_chk, r_s_phys_hiMpc=0.22, r_trunc_phys_hiMpc=1.40)
    assert np.all(np.isfinite(prof))
    assert prof[0] > prof[1] > prof[2] > prof[3] > prof[4] > 0.0
    assert np.isclose(prof[1], prof[2], rtol=1e-3)
    assert np.isclose(prof[3], prof[2], rtol=1e-3)
    assert prof[5] == 0.0 and prof[6] == 0.0

    z_eff = 0.40
    R_lam = 1.12  # comoving h^-1 Mpc -> R_lam_phys = 0.80 h^-1 Mpc
    r_trunc_phys = 1.40
    rs_true = 0.22
    amp_true = 12.5

    # Include outer 2-halo bins (R > R_lam) that MUST be ignored by the inner-core fitter
    R_com = np.array([0.08, 0.14, 0.22, 0.34, 0.50, 0.72, 0.98, 1.80, 3.00], dtype=np.float64)
    R_phys = R_com / (1.0 + z_eff)
    xi_true = amp_true * truncated_nfw_projected_profile(R_phys, rs_true, r_trunc_phys)
    xi_true[R_com > R_lam] = 5.0  # artificial outer 2-halo plateau that must not bias fit
    xi_err = 0.03 * np.maximum(xi_true, 0.1)

    rs_fit, amp_fit, chi2_red = fit_satellite_scale_radius_from_inner_xi_cl(
        R_com,
        xi_true,
        xi_err,
        R_lam_hiMpc=R_lam,
        r_trunc_phys_hiMpc=r_trunc_phys,
        z_eff=z_eff,
    )
    assert np.isclose(rs_fit, rs_true, rtol=1e-5)
    assert np.isclose(amp_fit, amp_true, rtol=1e-5)
    assert chi2_red < 1e-12

    # Seeded noisy recovery with default r_trunc_phys_hiMpc=None
    rng = np.random.default_rng(20270103)
    r_trunc_default = 2.0 * R_lam / (1.0 + z_eff)
    xi_inner = amp_true * truncated_nfw_projected_profile(R_phys[:7], rs_true, r_trunc_default)
    err_inner = 0.03 * xi_inner
    rs_noisy, amp_noisy, chi2_noisy = fit_satellite_scale_radius_from_inner_xi_cl(
        R_com[:7],
        xi_inner + rng.normal(0.0, err_inner),
        err_inner,
        R_lam_hiMpc=R_lam,
        z_eff=z_eff,
    )
    assert np.isclose(rs_noisy, rs_true, rtol=0.12)
    assert np.isclose(amp_noisy, amp_true, rtol=0.15)
    assert 0.0 < chi2_noisy < 5.0
