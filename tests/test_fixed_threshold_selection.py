"""Unit tests for fixed-threshold selection S_kj, phi_tr deconvolution, and CLensPy HMF x HOD counts."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from pydantic import ValidationError
from scipy.special import ndtr

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.selection.fixed_threshold_selection import (
    Costanzi21PoissonHODConfig,
    GammaHODConfig,
    LogNormalHODConfig,
    ModifiedSchechterAbundanceConfig,
    ObservedClusterCountsData,
    PenalizedLogSplineAbundanceConfig,
    compute_binned_selection_matrix,
    compute_cumulative_richness_selection,
    deconvolve_true_richness_abundance,
    evaluate_intrinsic_hod_weights,
    evaluate_modified_schechter_abundance,
    predict_cluster_counts_hmf_hod,
)
from redmapper_selfunc.selection.sightline_distributions import (
    CoxLevyLogNormalKernelConfig,
    EmgOrExponentialKernelConfig,
    SightlineDistributionResult,
    evaluate_sightline_distribution,
)
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig


def _linear_color_coord(sigma_c: float = 0.025) -> ColorStretchCoordinate:
    z_grid = np.linspace(0.10, 0.85, 76, dtype=np.float64)
    return ColorStretchCoordinate.from_arrays(z_grid, np.full_like(z_grid, sigma_c), z_ref=0.10)


def _smooth_gaussian_host_exceedance(
    deficit_grid: np.ndarray,
    lambda_tr: float,
    z_eff: float,
    lambda_cut: float,
    *,
    a_rec: float = 0.82,
    sigma_frac: float = 0.14,
) -> np.ndarray:
    """Fast analytical host exceedance P(lambda_1h >= deficit) for selection tests."""
    _ = (z_eff, lambda_cut)
    mu = a_rec * lambda_tr
    sig = max(np.sqrt(lambda_tr * a_rec * (1.0 - a_rec) + (sigma_frac * mu) ** 2), 1e-6)
    return np.where(deficit_grid <= 0.0, 1.0, ndtr((mu - deficit_grid) / sig))


def test_extra_forbid_rejects_truth_keys_on_counts_and_configs() -> None:
    """ObservedClusterCountsData and Step-4 Pydantic configs strictly reject simulation truth keys."""
    with pytest.raises(ValidationError):
        ObservedClusterCountsData.model_validate(
            {
                "lambda_edges": np.array([20.0, 30.0, 45.0]),
                "z_bin_edges": np.array([0.20, 0.35]),
                "counts_obs": np.array([[120.0], [50.0]]),
                "area_deg2": 1000.0,
                "M200m": np.array([1e14, 2e14]),
            }
        )
    with pytest.raises(ValidationError):
        ObservedClusterCountsData.model_validate(
            {
                "lambda_edges": np.array([20.0, 30.0, 45.0]),
                "z_bin_edges": np.array([0.20, 0.35]),
                "counts_obs": np.array([[120.0], [50.0]]),
                "area_deg2": 1000.0,
                "phi_tr_true": np.ones(10),
            }
        )
    with pytest.raises(ValidationError):
        ModifiedSchechterAbundanceConfig.model_validate({"halo_mass_prior": 1e14})
    with pytest.raises(ValidationError):
        PenalizedLogSplineAbundanceConfig.model_validate({"truth_knots": [1.0, 2.0]})
    with pytest.raises(ValidationError):
        Costanzi21PoissonHODConfig.model_validate({"extra_param": 1.0})
    with pytest.raises(ValidationError):
        GammaHODConfig.model_validate({"extra_param": 1.0})
    with pytest.raises(ValidationError):
        LogNormalHODConfig.model_validate({"extra_param": 1.0})


def test_cumulative_selection_monotonicity_exact_exponential_limit_and_partition_of_unity() -> None:
    """S_lambda is monotonic in lambda_cut and lambda_tr, matches exact analytic limit, and sum_k S_k <= 1."""
    lam_tr_grid = np.linspace(5.0, 140.0, 55, dtype=np.float64)
    sd_cl = evaluate_sightline_distribution(
        mu_2h=4.5,
        config=CoxLevyLogNormalKernelConfig(f_1g=0.72, alpha_grp=0.45, w_star_grp=4.0, sigma_lss_sq=0.10),
        d_lambda=0.05,
    )

    cuts = [20.0, 30.0, 45.0, 60.0]
    s_by_cut = [
        compute_cumulative_richness_selection(
            c, lam_tr_grid, 0.40, _smooth_gaussian_host_exceedance, sd_cl
        )
        for c in cuts
    ]
    for s_arr in s_by_cut:
        assert np.all((s_arr >= 0.0) & (s_arr <= 1.0))
        # Monotonically non-decreasing in intrinsic richness lambda_tr.
        assert np.all(np.diff(s_arr) >= -1e-12)

    # Monotonically non-increasing in threshold lambda_cut.
    for i in range(len(cuts) - 1):
        assert np.all(s_by_cut[i + 1] <= s_by_cut[i] + 1e-12)

    # Exact analytical limit: delta host lambda_1h = lambda_tr + pure exponential lambda_2h ~ Exp(1 / mu).
    mu_exp = 5.0
    sd_exp = evaluate_sightline_distribution(
        mu_2h=mu_exp,
        config=EmgOrExponentialKernelConfig(variant="zero_inflated_exponential", f_zero=0.0),
        d_lambda=0.02,
    )

    def _delta_host(deficit: np.ndarray, ltr: float, z: float, lcut: float) -> np.ndarray:
        _ = (z, lcut)
        return (ltr >= deficit).astype(np.float64)

    s_num = compute_cumulative_richness_selection(20.0, lam_tr_grid, 0.40, _delta_host, sd_exp)
    s_exact = np.where(lam_tr_grid >= 20.0, 1.0, np.exp(-(20.0 - lam_tr_grid) / mu_exp))
    assert np.allclose(s_num, s_exact, atol=2e-3)

    # Partition of unity across richness and redshift bins.
    coord = _linear_color_coord(sigma_c=0.025)
    pzc = PhotoZColorStretchConfig(mu_s=0.0, sigma_s_20=0.22, gamma_s=-0.35, nu_t=5.0)
    sel = compute_binned_selection_matrix(
        lambda_edges=[20.0, 30.0, 45.0, 60.0, np.inf],
        z_bin_edges=[0.20, 0.35, 0.50, 0.65],
        lambda_tr_grid=lam_tr_grid,
        z_grid=np.linspace(0.15, 0.70, 23, dtype=np.float64),
        host_exceedance_fn=_smooth_gaussian_host_exceedance,
        sightline_dist_fn=sd_cl,
        color_coord=coord,
        photoz_cfg=pzc,
    )
    assert sel.S_kj.shape == (4, 3, lam_tr_grid.size, 23)
    assert np.allclose(sel.S_kj, sel.S_k[:, None, :, :] * sel.S_j[None, :, :, :], atol=1e-14)
    assert np.all(np.sum(sel.S_k, axis=0) <= 1.0 + 1e-12)
    assert np.all(np.sum(sel.S_j, axis=0) <= 1.0 + 1e-12)
    assert np.all(np.sum(sel.S_kj, axis=(0, 1)) <= 1.0 + 1e-12)


def test_deconvolve_modified_schechter_exact_noiseless_poisson_and_jackknife() -> None:
    """Direct forward deconvolution recovers exact ModifiedSchechter phi_tr (poisson and jackknife)."""
    lam_edges = np.array([15.0, 20.0, 25.0, 32.0, 40.0, 50.0, 65.0, 85.0, 115.0, 160.0, np.inf])
    z_edges = np.array([0.30, 0.45])
    lam_tr_grid = np.geomspace(5.0, 260.0, 90, dtype=np.float64)
    z_grid = np.array([0.375], dtype=np.float64)

    sd_cl = evaluate_sightline_distribution(
        mu_2h=4.2,
        config=CoxLevyLogNormalKernelConfig(f_1g=0.75, alpha_grp=0.50, w_star_grp=3.8, sigma_lss_sq=0.10),
        d_lambda=0.05,
    )
    sel = compute_binned_selection_matrix(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        host_exceedance_fn=_smooth_gaussian_host_exceedance,
        sightline_dist_fn=sd_cl,
    )

    area_deg2 = 5000.0
    true_params = dict(phi_star=120.0, lambda_star=42.0, gamma=1.35, beta=1.12)
    phi_true = evaluate_modified_schechter_abundance(
        lam_tr_grid[:, None],
        z_grid[None, :],
        **true_params,
    )
    counts_exact = sel.predict_counts_from_phi_tr(phi_true, area_deg2)
    assert np.all(counts_exact > 0.0)

    # 1. Exact Poisson deconvolution with free beta starting far from truth.
    counts_data_pois = ObservedClusterCountsData(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        counts_obs=counts_exact,
        area_deg2=area_deg2,
    )
    cfg_sch = ModifiedSchechterAbundanceConfig(
        phi_star_init=30.0,
        lambda_star_init=28.0,
        gamma_init=1.0,
        beta_init=1.0,
        fix_beta=False,
    )
    res_pois = deconvolve_true_richness_abundance(
        counts_data_pois, sel, cfg_sch, likelihood_mode="poisson"
    )
    assert res_pois.converged
    assert res_pois.best_fit_params["phi_star"] == pytest.approx(true_params["phi_star"], rel=1e-3)
    assert res_pois.best_fit_params["lambda_star"] == pytest.approx(true_params["lambda_star"], rel=1e-3)
    assert res_pois.best_fit_params["gamma"] == pytest.approx(true_params["gamma"], rel=1e-3)
    assert res_pois.best_fit_params["beta"] == pytest.approx(true_params["beta"], rel=1e-3)
    assert np.allclose(res_pois.counts_model, counts_exact, rtol=1e-5)

    # Verify Bayes posterior normalization and Delta N_2h = Delta lambda_2h / D_lambda.
    post_norm = np.einsum(
        "ijlz,l,z->ij",
        res_pois.posterior_lambda_tr_z,
        sel.d_lambda_tr,
        sel.dz_weights,
    )
    assert np.allclose(post_norm, 1.0, atol=1e-12)
    assert np.allclose(
        res_pois.delta_N_2h_kj,
        res_pois.delta_lambda_2h_kj / res_pois.D_lambda_kj,
        rtol=1e-12,
    )
    assert np.all(res_pois.delta_lambda_2h_kj > 0.0)

    # 2. Exact jackknife Gaussian deconvolution with correlated SPD covariance.
    n_obs = counts_exact.size
    sig_diag = np.sqrt(np.maximum(counts_exact.ravel(), 1.0)) * 1.15
    rho_mat = 0.15 * np.ones((n_obs, n_obs)) + 0.85 * np.eye(n_obs)
    cov_jk = np.outer(sig_diag, sig_diag) * rho_mat
    counts_data_jk = ObservedClusterCountsData(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        counts_obs=counts_exact,
        area_deg2=area_deg2,
        cov_jackknife=cov_jk,
    )
    res_jk = deconvolve_true_richness_abundance(
        counts_data_jk, sel, cfg_sch, likelihood_mode="jackknife"
    )
    assert res_jk.converged
    assert res_jk.best_fit_params["lambda_star"] == pytest.approx(true_params["lambda_star"], rel=1e-3)
    assert res_jk.best_fit_params["gamma"] == pytest.approx(true_params["gamma"], rel=1e-3)
    assert np.allclose(res_jk.counts_model, counts_exact, rtol=1e-4)

    # 3. Seeded Poisson noisy recovery.
    rng = np.random.default_rng(20270101)
    counts_noisy = rng.poisson(counts_exact).astype(np.float64)
    counts_data_noisy = ObservedClusterCountsData(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        counts_obs=counts_noisy,
        area_deg2=area_deg2,
    )
    cfg_sch_fixed = ModifiedSchechterAbundanceConfig(
        phi_star_init=50.0,
        lambda_star_init=35.0,
        gamma_init=1.2,
        beta_init=1.12,
        fix_beta=True,
    )
    res_noisy = deconvolve_true_richness_abundance(
        counts_data_noisy, sel, cfg_sch_fixed, likelihood_mode="poisson"
    )
    assert res_noisy.converged
    assert res_noisy.best_fit_params["lambda_star"] == pytest.approx(true_params["lambda_star"], rel=0.10)
    assert res_noisy.best_fit_params["gamma"] == pytest.approx(true_params["gamma"], rel=0.12)


def test_deconvolve_penalized_log_spline_noiseless_and_noisy() -> None:
    """PenalizedLogSpline recovers smooth phi_tr from noiseless and Poisson synthetic counts."""
    lam_edges = np.array([15.0, 20.0, 26.0, 34.0, 44.0, 58.0, 76.0, 100.0, 135.0, np.inf])
    z_edges = np.array([0.30, 0.45])
    lam_tr_grid = np.geomspace(6.0, 220.0, 80, dtype=np.float64)
    z_grid = np.array([0.375], dtype=np.float64)

    sd_cl = evaluate_sightline_distribution(
        mu_2h=4.0,
        config=CoxLevyLogNormalKernelConfig(f_1g=0.75, alpha_grp=0.50, w_star_grp=3.5, sigma_lss_sq=0.09),
        d_lambda=0.05,
    )
    sel = compute_binned_selection_matrix(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        host_exceedance_fn=_smooth_gaussian_host_exceedance,
        sightline_dist_fn=sd_cl,
    )

    area_deg2 = 4000.0
    phi_true = evaluate_modified_schechter_abundance(
        lam_tr_grid[:, None],
        z_grid[None, :],
        phi_star=150.0,
        lambda_star=38.0,
        gamma=1.45,
        beta=1.0,
    )
    counts_exact = sel.predict_counts_from_phi_tr(phi_true, area_deg2)

    spline_cfg = PenalizedLogSplineAbundanceConfig(n_knots=8, spline_degree=3, alpha_reg=1e-4)
    counts_data = ObservedClusterCountsData(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        counts_obs=counts_exact,
        area_deg2=area_deg2,
    )
    res_sp = deconvolve_true_richness_abundance(counts_data, sel, spline_cfg, likelihood_mode="poisson")
    assert res_sp.converged
    assert res_sp.abundance_form == "penalized_log_spline"
    assert res_sp.penalty >= 0.0
    assert np.allclose(res_sp.counts_model, counts_exact, rtol=2e-3)
    # Check intrinsic phi_tr recovery across well-constrained richness support [20, 110].
    well_constrained = (lam_tr_grid >= 20.0) & (lam_tr_grid <= 110.0)
    rel_err = np.abs(res_sp.phi_tr_grid[well_constrained, 0] - phi_true[well_constrained, 0]) / phi_true[well_constrained, 0]
    assert float(np.median(rel_err)) < 0.03

    # Seeded Poisson draw under jackknife likelihood.
    rng = np.random.default_rng(42)
    counts_noisy = rng.poisson(counts_exact).astype(np.float64)
    cov_jk = np.diag(np.maximum(counts_noisy.ravel(), 1.0))
    counts_jk = ObservedClusterCountsData(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        counts_obs=counts_noisy,
        area_deg2=area_deg2,
        cov_jackknife=cov_jk,
    )
    res_sp_jk = deconvolve_true_richness_abundance(
        counts_jk,
        sel,
        PenalizedLogSplineAbundanceConfig(n_knots=7, spline_degree=3, alpha_reg=1.0),
        likelihood_mode="jackknife",
    )
    assert res_sp_jk.converged
    post_norm = np.einsum(
        "ijlz,l,z->ij",
        res_sp_jk.posterior_lambda_tr_z,
        sel.d_lambda_tr,
        sel.dz_weights,
    )
    assert np.allclose(post_norm, 1.0, atol=1e-12)


def test_clenspy_hmf_hod_all_three_variants_and_astropy_input() -> None:
    """CLensPy HMF x all 3 HOD variants work with CosmologyBundle and FlatLambdaCDM."""
    lam_edges = np.array([20.0, 30.0, 45.0, 60.0, np.inf])
    z_edges = np.array([0.20, 0.35, 0.50])
    lam_tr_grid = np.geomspace(2.0, 260.0, 70, dtype=np.float64)
    z_grid = np.linspace(0.18, 0.52, 9, dtype=np.float64)
    m_grid = np.geomspace(5.0e12, 3.0e15, 65, dtype=np.float64)

    coord = _linear_color_coord(sigma_c=0.025)
    pzc = PhotoZColorStretchConfig(mu_s=0.0, sigma_s_20=0.22, gamma_s=-0.35, nu_t=5.0)
    sd_cl = evaluate_sightline_distribution(
        mu_2h=4.0,
        config=CoxLevyLogNormalKernelConfig(f_1g=0.75, alpha_grp=0.50, w_star_grp=3.5, sigma_lss_sq=0.10),
        d_lambda=0.05,
    )
    sel = compute_binned_selection_matrix(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        host_exceedance_fn=_smooth_gaussian_host_exceedance,
        sightline_dist_fn=sd_cl,
        color_coord=coord,
        photoz_cfg=pzc,
    )

    bundle = get_cosmology_bundle(CosmologyConfig(H0=70.0, Omega_m0=0.30, Omega_b0=0.048, sigma_8=0.81))
    astropy_cosmo = FlatLambdaCDM(H0=70.0, Om0=0.30, Ob0=0.048)

    hod_variants = [
        Costanzi21PoissonHODConfig(M_min_hiMsun=5.0e11, M_1_hiMsun=7.0e12, alpha_sat=0.95, sigma_intr=0.20),
        GammaHODConfig(mu_piv=20.0, M_pivot_hiMsun=1.15e14, alpha_M=0.95, sigma_intr=0.25),
        LogNormalHODConfig(mu_sat_0=20.0, M_pivot_hiMsun=1.15e14, alpha_sat=0.95, sigma_ln=0.25),
    ]

    for hod in hod_variants:
        w_hod = evaluate_intrinsic_hod_weights(lam_tr_grid, m_grid, z_grid, hod)
        assert w_hod.shape == (m_grid.size, lam_tr_grid.size, z_grid.size)
        assert np.all(w_hod >= 0.0)
        assert np.all(np.sum(w_hod, axis=1) <= 1.0 + 1e-12)
        # Cluster-mass halos (~2e14 h^-1 Msun) have nearly 100% mass inside [2, 260].
        mid_m = int(np.argmin(np.abs(m_grid - 2.0e14)))
        assert float(np.sum(w_hod[mid_m, :, 4])) > 0.98

        pred = predict_cluster_counts_hmf_hod(
            sel,
            hod,
            bundle,
            area_deg2=5000.0,
            M_grid_hiMsun=m_grid,
        )
        assert pred.counts_ij.shape == (4, 2)
        assert pred.S_ij_mz.shape == (4, 2, m_grid.size, z_grid.size)
        assert np.all(pred.counts_ij > 0.0)
        # Higher richness bins contain fewer clusters in every redshift bin.
        assert np.all(np.diff(pred.counts_ij[:, 0]) < 0.0)
        assert np.all(np.diff(pred.counts_ij[:, 1]) < 0.0)
        assert "fiducial/trial flat-LCDM cosmology" in pred.cosmology_note

    # Verify Astropy FlatLambdaCDM produces identical counts to matching CosmologyBundle.
    pred_bundle = predict_cluster_counts_hmf_hod(
        sel, hod_variants[0], bundle, area_deg2=5000.0, M_grid_hiMsun=m_grid
    )
    pred_astropy = predict_cluster_counts_hmf_hod(
        sel,
        hod_variants[0],
        astropy_cosmo,
        area_deg2=5000.0,
        M_grid_hiMsun=m_grid,
        sigma_8=0.81,
        n_s=0.96,
    )
    assert np.allclose(pred_astropy.counts_ij, pred_bundle.counts_ij, rtol=1e-10)

    # Higher sigma_8 strictly increases cluster counts in every richness bin.
    pred_hi_s8 = predict_cluster_counts_hmf_hod(
        sel,
        hod_variants[0],
        astropy_cosmo,
        area_deg2=5000.0,
        M_grid_hiMsun=m_grid,
        sigma_8=0.86,
        n_s=0.96,
    )
    assert np.all(pred_hi_s8.counts_ij > pred_astropy.counts_ij)

    # Explicit 5D mass-dependent tensor path matches BinnedSelectionMatrix path exactly.
    s_ij_5d = np.broadcast_to(sel.S_kj[:, :, :, None, :], (4, 2, lam_tr_grid.size, m_grid.size, z_grid.size))
    pred_5d = predict_cluster_counts_hmf_hod(
        s_ij_5d,
        hod_variants[1],
        bundle,
        area_deg2=5000.0,
        M_grid_hiMsun=m_grid,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        dz_weights=sel.dz_weights,
    )
    pred_mat = predict_cluster_counts_hmf_hod(
        sel, hod_variants[1], bundle, area_deg2=5000.0, M_grid_hiMsun=m_grid
    )
    assert np.allclose(pred_5d.counts_ij, pred_mat.counts_ij, rtol=1e-12)


def test_single_aperture_bin_sightline_bias_with_aperture_growing_mu2h() -> None:
    """Aperture-growing mu_2h(R_k) yields exact single-aperture bin Delta lambda_2h with zero mismatch bias."""
    lam_edges = np.array([20.0, 30.0, 45.0, 60.0, np.inf])
    z_edges = np.array([0.30, 0.45])
    lam_tr_grid = np.array([10.0, 18.0, 25.0, 38.0, 52.0, 75.0], dtype=np.float64)
    z_grid = np.array([0.375], dtype=np.float64)

    def _mu2h_of_cut(lcut: float) -> float:
        # Steeply growing sightline richness with aperture radius R_lambda ~ lambda_cut^0.2.
        return 3.5 * ((lcut / 20.0) ** 0.60)

    def _aperture_growing_sightline(ltr: float, z: float, lcut: float) -> SightlineDistributionResult:
        _ = (ltr, z)
        return evaluate_sightline_distribution(
            mu_2h=_mu2h_of_cut(lcut),
            config=EmgOrExponentialKernelConfig(variant="zero_inflated_exponential", f_zero=0.0),
            d_lambda=0.02,
        )

    def _delta_host(deficit: np.ndarray, ltr: float, z: float, lcut: float) -> np.ndarray:
        _ = (z, lcut)
        return (ltr >= deficit).astype(np.float64)

    sel = compute_binned_selection_matrix(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        host_exceedance_fn=_delta_host,
        sightline_dist_fn=_aperture_growing_sightline,
    )

    # Confirm reference richnesses: geometric midpoints for finite bins, lower edge for open bin.
    expected_refs = np.array([np.sqrt(20.0 * 30.0), np.sqrt(30.0 * 45.0), np.sqrt(45.0 * 60.0), 60.0])
    assert np.allclose(sel.lambda_ref_bins, expected_refs, rtol=1e-12)

    # Verify mu_2h_bin and D_lambda_bin match R_ref,k (not lower edge R_k) and Delta lambda_2h_bin
    # equals the exact analytical truncated-exponential conditional bias at R_ref,k.
    for ik in range(4):
        l_lo = float(lam_edges[ik])
        l_hi = float(lam_edges[ik + 1])
        mu_ref = _mu2h_of_cut(float(expected_refs[ik]))
        assert np.allclose(sel.mu_2h_bin[ik, :, 0], mu_ref, rtol=1e-10)
        # Pure exponential has Var = mu^2 => D_lambda = mu_ref.
        assert np.allclose(sel.D_lambda_bin[ik, :, 0], mu_ref, rtol=1e-10)

        for il, ltr in enumerate(lam_tr_grid):
            a = max(l_lo - float(ltr), 0.0)
            if np.isinf(l_hi):
                # E[X | X >= a] - mu = a.
                expected_bias = a
            else:
                b = l_hi - float(ltr)
                if b <= a:
                    expected_bias = 0.0
                else:
                    span = b - a
                    # E[X | X in [a, b)] = a + mu - span * exp(-span/mu) / (1 - exp(-span/mu))
                    expected_bias = a - span * np.exp(-span / mu_ref) / (1.0 - np.exp(-span / mu_ref))
            assert sel.delta_lambda_2h_bin[ik, il, 0] == pytest.approx(expected_bias, abs=2e-2)
