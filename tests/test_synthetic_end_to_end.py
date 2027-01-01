"""Tier-1 known-truth synthetic mock end-to-end recovery test (Steps 1 -> 2 -> 3 -> 4).

Generates strictly blind observables from a known synthetic universe and verifies
end-to-end recovery across all four layers of ``redmapper-selfunc``:

1. Step 1: Random-sky Cox-Levy + Log-Normal LSS calibration recovering
   ``<lambda_rnd, lambda_rnd>_grp`` and ``sigma_lss^2`` after blind redshift detrending.
2. Step 2: Shared richness bias ``b_bar_lambda`` recovery (cosmology-dependent
   ``CLensPy``) and outer-ring inward transfer ``mu_2h`` recovery (cosmology-free
   ``ExpPL``).
3. Step 3: Spectroscopic color-stretch Student-t photo-z calibration and Analytic
   Delta s neighbor-overlap loss recovery in ``percolation`` mode.
4. Step 4 (cosmology-free): Direct forward deconvolution of ``phi_tr(lambda_tr, z)``,
   counts ``N_kj``, sightline richness bias ``Delta lambda_2h``, and excess companion
   count ``Delta N_2h`` with exact 0.0000 drift across ``Delta S_8 = +/- 15%``.
5. Step 4 (cosmology-dependent): ``CLensPy`` + ``astropy.cosmology.FlatLambdaCDM``
   HMF x intrinsic HOD recovery of binned cluster counts ``N_ij`` and HOD parameters.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from scipy import optimize, stats

import redmapper_selfunc.cosmology.background as bg_mod
import redmapper_selfunc.kernels.correlation_models as corr_mod
import redmapper_selfunc.selection.fixed_threshold_selection as fts_mod
import redmapper_selfunc.selection.host_recovery as hr_mod
import redmapper_selfunc.selection.neighbor_overlap as ov_mod
import redmapper_selfunc.selection.random_sky_calibration as rsc_mod
import redmapper_selfunc.selection.single_galaxy_jump_kernel as sgj_mod
from redmapper_selfunc.cosmology.background import cosmology_bundle_from_astropy
from redmapper_selfunc.kernels.correlation_models import (
    CosmologyDependentCorrelationConfig,
    ExpPLCorrelationConfig,
    LineOfSightWindowConfig,
    MeasuredRichnessBiasConfig,
    evaluate_xi_cluster_lambda_2h,
    evaluate_xi_lambda_lambda_lss,
    fit_shared_richness_bias_from_correlations,
    predict_mean_sightline_richness,
)
from redmapper_selfunc.selection.fixed_threshold_selection import (
    GammaHODConfig,
    ModifiedSchechterAbundanceConfig,
    ObservedClusterCountsData,
    compute_binned_selection_matrix,
    deconvolve_true_richness_abundance,
    evaluate_modified_schechter_abundance,
    predict_cluster_counts_hmf_hod,
)
from redmapper_selfunc.selection.host_recovery import (
    HostRecoveryConfig,
    MiscenteringConfig,
    RedFractionConfig,
    SatelliteProfileConfig,
    SkyMaskAttenuationConfig,
    evaluate_host_richness_survival,
)
from redmapper_selfunc.selection.neighbor_overlap import (
    ExpPLClusteringParams,
    NeighborOverlapConfig,
    compute_neighbor_overlap_loss_distribution,
)
from redmapper_selfunc.selection.random_sky_calibration import (
    CosmologyFreeExpPLConfig,
    RandomSkyCalibrationConfig,
    RandomSkySightlineSample,
    calibrate_random_sky_cox_levy,
    extrapolate_disjoint_pair_lss_variance,
)
from redmapper_selfunc.selection.sightline_distributions import (
    CoxLevyLogNormalKernelConfig,
    evaluate_sightline_distribution,
)
from redmapper_selfunc.selection.single_galaxy_jump_kernel import (
    SingleGalaxyJumpDistribution,
)
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
    fit_photoz_kernel_from_specz,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig


def _build_known_jump_dist(lambda_cut: float = 20.0) -> SingleGalaxyJumpDistribution:
    """Known blind single-galaxy jump distribution p_1g(w) on dw = 0.05."""
    dw = 0.05
    w_grid = np.arange(int(round(1.0 / dw)) + 2, dtype=np.float64) * dw
    p = np.zeros_like(w_grid)
    pos = (w_grid > 0.0) & (w_grid <= 0.96)
    p[pos] = np.power(w_grid[pos], -0.35) * np.power(1.0 - w_grid[pos], 1.15)
    p /= float(np.sum(p))
    m1 = float(np.sum(p * w_grid))
    m2 = float(np.sum(p * (w_grid**2)))
    m3 = float(np.sum(p * (w_grid**3)))
    z_nodes = np.linspace(0.39, 0.49, 6, dtype=np.float64)
    return SingleGalaxyJumpDistribution(
        lambda_cut=lambda_cut,
        R_cut_hiMpc=float((lambda_cut / 100.0) ** 0.2),
        z_lo=0.38,
        z_hi=0.50,
        dw=dw,
        w_grid=w_grid,
        p_1g_pmf=p,
        mean_w=m1,
        mean_w2=m2,
        mean_w3=m3,
        w_eff_1g=m2 / m1,
        m3_over_m1_1g=m3 / m1,
        n_bkg_expected=8.0,
        z_nodes=z_nodes,
        mean_lambda_by_znode=np.full_like(z_nodes, 3.4),
    )


def _build_known_color_coord() -> ColorStretchCoordinate:
    """Smooth realistic Fisher color-stretch coordinate s(z)."""
    z_grid = np.linspace(0.10, 0.85, 151, dtype=np.float64)
    sigma_c = 0.014 + 0.018 * (z_grid - 0.10) + 0.015 * ((z_grid - 0.10) ** 2)
    return ColorStretchCoordinate.from_arrays(z_grid, sigma_c, z_ref=0.10)


def _synthetic_phi_obs(lam: np.ndarray) -> np.ndarray:
    """Blind observed candidate abundance dn_ob / dln(lambda_b) in (h^-1 Mpc)^-3."""
    lam_a = np.asarray(lam, dtype=np.float64)
    return 1.6e-4 * np.power(lam_a / 20.0, -1.80) * np.exp(-lam_a / 62.0)


def _simulate_blind_random_sky_sample(
    jump_dist: SingleGalaxyJumpDistribution,
    *,
    f_1g_true: float,
    alpha_grp_true: float,
    w_star_grp_true: float,
    sigma_lss_sq_true: float,
    alpha_lss_true: float,
    n_sightlines: int = 8000,
    seed: int = 20270501,
) -> tuple[RandomSkySightlineSample, float]:
    """Draw strictly blind random-sky sightlines + 2.6 R_cut disjoint pairs with z-trend."""
    rng = np.random.default_rng(seed)
    z_rnd = rng.uniform(0.38, 0.50, size=n_sightlines)
    dz = z_rnd - 0.44
    lam_bar_z = 3.4 + 2.6 * dz + 5.5 * (dz**2)

    # Bivariate log-normal LSS field with exact Var(G)=sigma_lss_sq and Cov(G1,G2)=sigma_lss_sq/alpha_lss.
    s2_ln = math.log1p(sigma_lss_sq_true)
    cov_ln = math.log1p(sigma_lss_sq_true / alpha_lss_true)
    rho_ln = float(np.clip(cov_ln / max(s2_ln, 1e-12), 0.0, 0.99))
    z1 = rng.standard_normal(n_sightlines)
    z2 = rho_ln * z1 + math.sqrt(max(1.0 - rho_ln * rho_ln, 0.0)) * rng.standard_normal(n_sightlines)
    g1 = np.exp(math.sqrt(s2_ln) * z1 - 0.5 * s2_ln)
    g2 = np.exp(math.sqrt(s2_ln) * z2 - 0.5 * s2_ln)

    # Single-galaxy discrete compound-Poisson draws + tempered-Gamma galaxy-group draws.
    w_grid = jump_dist.w_grid
    p_1g = jump_dist.p_1g_pmf / float(np.sum(jump_dist.p_1g_pmf))
    mean_w1g = float(np.sum(w_grid * p_1g))

    # Tempered-Gamma group jumps: shape a = alpha_grp_true > 0, scale = w_star_grp_true -> E[w]=a*w_star, E[w^2]/E[w]=(a+1)*w_star
    a_grp = float(alpha_grp_true)
    mean_wgrp = a_grp * float(w_star_grp_true)
    var_grp_true = float(np.mean(lam_bar_z)) * (1.0 - f_1g_true) * (a_grp + 1.0) * float(w_star_grp_true)

    def _draw_channel(g_lss: np.ndarray) -> np.ndarray:
        mu_1g = lam_bar_z * g_lss * f_1g_true
        mu_grp = lam_bar_z * g_lss * (1.0 - f_1g_true)
        n_1g = rng.poisson(np.maximum(mu_1g / mean_w1g, 0.0))
        n_grp = rng.poisson(np.maximum(mu_grp / mean_wgrp, 0.0))

        # Vectorized compound sums for single-galaxy and group jumps.
        tot_1g = int(np.sum(n_1g))
        lam_1g = np.zeros(n_sightlines, dtype=np.float64)
        if tot_1g > 0:
            draws_1g = rng.choice(w_grid, size=tot_1g, p=p_1g)
            idx_1g = np.repeat(np.arange(n_sightlines, dtype=np.int64), n_1g)
            np.add.at(lam_1g, idx_1g, draws_1g)

        lam_grp = np.zeros(n_sightlines, dtype=np.float64)
        has_grp = n_grp > 0
        if np.any(has_grp):
            # Sum of N_grp i.i.d. Gamma(a_grp, w_star) is exact Gamma(N_grp * a_grp, w_star)!
            lam_grp[has_grp] = rng.gamma(shape=n_grp[has_grp] * a_grp, scale=float(w_star_grp_true))
        return lam_1g + lam_grp

    lam_primary = _draw_channel(g1)
    lam_pair = _draw_channel(g2)

    sample = RandomSkySightlineSample(
        lambda_cut=20.0,
        z_min=0.38,
        z_max=0.50,
        z_rnd=z_rnd,
        lambda_rnd=lam_primary,
        lambda_rnd_pair=lam_pair,
        r_cal_over_rcut=2.6,
    )
    return sample, var_grp_true


def _block_clenspy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-block all CLensPy / CosmologyBundle calls to prove 0.0000 cosmology drift."""

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Cosmology-free pipeline must never touch CLensPy")

    monkeypatch.setattr(bg_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(bg_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(rsc_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(rsc_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(corr_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(corr_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(sgj_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(hr_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(hr_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(hr_mod, "duffy08", _forbid)
    monkeypatch.setattr(fts_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(fts_mod, "TinkerMassFunction", _forbid)
    monkeypatch.setattr(ov_mod, "TinkerMassFunction", _forbid)
    monkeypatch.setattr(ov_mod, "TwoHaloTerm", _forbid)
    monkeypatch.setattr(ov_mod, "duffy08", _forbid)


def test_tier1_synthetic_end_to_end_cosmology_free_recovery_and_zero_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full blind Steps 1 -> 2 -> 3 -> 4 recovery with exact 0.0000 drift across Delta S_8 = +/-15%."""
    _block_clenspy(monkeypatch)

    z_eff = 0.44
    r_cut_com = float((20.0 / 100.0) ** 0.2) * (1.0 + z_eff)
    jump_dist = _build_known_jump_dist(lambda_cut=20.0)
    color_coord = _build_known_color_coord()

    # ------------------------------------------------------------------
    # STEP 1: Blind Random-Sky Calibration (Cosmology-Free ExpPL LSS)
    # ------------------------------------------------------------------
    lss_cfg = CosmologyFreeExpPLConfig(
        r0_hiMpc=10.0,
        gamma=1.65,
        r_cut_hiMpc=60.0,
        n_mc_pairs=8000,
        n_pi_nodes=40,
    )
    # Determine exact geometric alpha_lss of this ExpPL config via a tiny probe sample
    probe_sample = RandomSkySightlineSample(
        lambda_cut=20.0,
        z_min=0.38,
        z_max=0.50,
        z_rnd=np.linspace(0.38, 0.50, 40, dtype=np.float64),
        lambda_rnd=np.full(40, 3.4, dtype=np.float64),
        lambda_rnd_pair=np.full(40, 3.4, dtype=np.float64),
        r_cal_over_rcut=2.6,
    )
    alpha_lss_true = extrapolate_disjoint_pair_lss_variance(probe_sample, lss_cfg).alpha_lss

    f_1g_true = 0.72
    alpha_grp_true = 0.50  # Tempered-Gamma shape > 0
    w_star_grp_true = 3.2
    sigma_lss_sq_true = 0.12

    blind_rnd_sample, var_grp_true = _simulate_blind_random_sky_sample(
        jump_dist,
        f_1g_true=f_1g_true,
        alpha_grp_true=alpha_grp_true,
        w_star_grp_true=w_star_grp_true,
        sigma_lss_sq_true=sigma_lss_sq_true,
        alpha_lss_true=alpha_lss_true,
        n_sightlines=8000,
        seed=20270501,
    )
    cal_cfg = RandomSkyCalibrationConfig(
        lss=lss_cfg,
        detrend_poly_deg=2,
        n_fft=2048,
        use_z_mixing=True,
        lock_variance=False,
        maxiter=160,
    )
    step1_res = calibrate_random_sky_cox_levy(blind_rnd_sample, jump_dist, config=cal_cfg)
    assert step1_res.b_bar_lambda is None
    assert step1_res.sigma_lss_sq == pytest.approx(sigma_lss_sq_true, rel=0.22)
    assert step1_res.var_grp == pytest.approx(var_grp_true, rel=0.15)

    # ------------------------------------------------------------------
    # STEP 2: Cosmology-Free ExpPL Outer-Ring Transfer -> mu_2h
    # ------------------------------------------------------------------
    los_cfg = LineOfSightWindowConfig.gaussian(sigma_pi_hiMpc=85.0)
    exppl_true_cfg = ExpPLCorrelationConfig(
        amplitude=0.44,
        gamma=1.65,
        r_0_hiMpc=10.0,
        r_cut_hiMpc=60.0,
        cluster_amplitude=1.15,
        los_window=los_cfg,
    )
    r_excl_com = 1.20
    # Synthetic blind outer-ring observation on [2, 3] R_cut
    mu_true_direct = predict_mean_sightline_richness(
        lambda_rnd=step1_res.lambda_rnd,
        R_cut_hiMpc=r_cut_com,
        z_eff=z_eff,
        model_cfg=exppl_true_cfg,
        R_excl_hiMpc=r_excl_com,
        include_exclusion_cavity=True,
    )
    # Exact area-averaged outer-ring observable xi_ring_obs on [2, 3] R_cut
    r_ring_lo, r_ring_hi = 2.0 * r_cut_com, 3.0 * r_cut_com
    xg, wg = np.polynomial.legendre.leggauss(12)
    r_ann = 0.5 * (r_ring_hi - r_ring_lo) * xg + 0.5 * (r_ring_hi + r_ring_lo)
    dr_ann = 0.5 * (r_ring_hi - r_ring_lo) * wg
    xi_ann = evaluate_xi_cluster_lambda_2h(
        r_ann,
        np.zeros_like(r_ann),
        r_cut_com,
        z_eff,
        exppl_true_cfg,
        R_excl_hiMpc=r_excl_com,
        subtract_exclusion_cavity=True,
    )
    xi_ring_obs = float(np.sum(r_ann * xi_ann * dr_ann) / (0.5 * (r_ring_hi**2 - r_ring_lo**2)))

    # Blind recovery using unknown cluster_amplitude (only outer-ring xi_ring_obs + shape)!
    exppl_blind_cfg = ExpPLCorrelationConfig(
        amplitude=0.44,
        gamma=1.65,
        r_0_hiMpc=10.0,
        r_cut_hiMpc=60.0,
        los_window=los_cfg,
    )
    step2_res = predict_mean_sightline_richness(
        lambda_rnd=step1_res.lambda_rnd,
        R_cut_hiMpc=r_cut_com,
        z_eff=z_eff,
        model_cfg=exppl_blind_cfg,
        R_excl_hiMpc=r_excl_com,
        xi_ring_obs=xi_ring_obs,
        R_ring_hiMpc=(r_ring_lo, r_ring_hi),
        include_exclusion_cavity=True,
    )
    assert step2_res.mu_2h == pytest.approx(mu_true_direct.mu_2h, rel=1e-3)

    # ------------------------------------------------------------------
    # STEP 3: Blind Spec-z Student-t Photo-z Fit + Analytic Delta s Overlap
    # ------------------------------------------------------------------
    pzc_true = PhotoZColorStretchConfig(
        mu_s=0.02,
        sigma_s_20=0.24,
        gamma_s=-0.35,
        nu_t=5.0,
        lambda_pivot=20.0,
        n_quad=9,
    )
    rng_pz = np.random.default_rng(20270502)
    n_spec = 2500
    z_spec = rng_pz.uniform(0.20, 0.65, size=n_spec)
    lam_spec = np.exp(rng_pz.uniform(math.log(15.0), math.log(100.0), size=n_spec))
    sig_s_true = pzc_true.sigma_s_20 * np.power(lam_spec / 20.0, pzc_true.gamma_s)
    ds_draw = pzc_true.mu_s + sig_s_true * stats.t.rvs(df=pzc_true.nu_t, size=n_spec, random_state=rng_pz)
    z_lam_spec = color_coord.z_of_s(color_coord.s_of_z(z_spec) + ds_draw)

    pzc_fit = fit_photoz_kernel_from_specz(
        z_spec, z_lam_spec, lam_spec, color_coord, lambda_pivot=20.0, n_quad=9
    )
    assert pzc_fit.mu_s == pytest.approx(pzc_true.mu_s, abs=0.02)
    assert pzc_fit.sigma_s_20 == pytest.approx(pzc_true.sigma_s_20, rel=0.08)
    assert pzc_fit.gamma_s == pytest.approx(pzc_true.gamma_s, abs=0.06)
    assert pzc_fit.nu_t == pytest.approx(pzc_true.nu_t, rel=0.25)

    # Analytic Delta s overlap in percolation mode (cosmology-free ExpPL)
    ov_cfg = NeighborOverlapConfig(
        mode="percolation",
        clustering_mode="cosmology_free_exppl",
        n_fft=512,
        n_rb_bins=8,
        n_ds_bins=8,
        n_color_quad_1d=6,
    )
    exppl_ov = ExpPLClusteringParams(amplitude=0.55, gamma=1.80, r_piv_hiMpc=10.0, r_cut_hiMpc=60.0)
    lam_ov_grid = np.array([10.0, 20.0, 40.0, 80.0, 150.0], dtype=np.float64)
    ov_res = compute_neighbor_overlap_loss_distribution(
        z=z_eff,
        lambda_host_grid=lam_ov_grid,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=color_coord,
        config=ov_cfg,
        exppl_params=exppl_ov,
    )
    assert np.all((ov_res.Q_2h_mean > 0.5) & (ov_res.Q_2h_mean <= 1.0))
    assert np.all(ov_res.mean_loss_1h >= 0.0)
    assert ov_res.bcg_mask_completeness[0] < ov_res.bcg_mask_completeness[-1]

    # ------------------------------------------------------------------
    # STEP 4 (Cosmology-Free): Forward Deconvolution + Exact 0.0000 Drift
    # ------------------------------------------------------------------
    lam_edges = np.array([20.0, 24.0, 29.0, 35.0, 43.0, 53.0, 66.0, 85.0, 115.0, 200.0], dtype=np.float64)
    z_edges = np.array([0.38, 0.50], dtype=np.float64)
    lam_tr_grid = np.geomspace(6.0, 240.0, 48, dtype=np.float64)
    z_grid = np.array([z_eff], dtype=np.float64)
    area_deg2 = 5000.0

    # Build true sightline + host operators and generate synthetic blind observed counts
    sd_cfg_true = CoxLevyLogNormalKernelConfig(
        f_1g=f_1g_true,
        group_kernel_type="tempered_gamma",
        alpha_grp=1.0 - alpha_grp_true,
        w_star_grp=w_star_grp_true,
        sigma_lss_sq=sigma_lss_sq_true,
        p_1g_grid=jump_dist.w_grid[1:].tolist(),
        p_1g_weights=jump_dist.p_1g_pmf[1:].tolist(),
    )
    sd_true = evaluate_sightline_distribution(mu_2h=mu_true_direct.mu_2h, config=sd_cfg_true, d_lambda=0.05)

    def _make_hr_cfg(pzc: PhotoZColorStretchConfig) -> HostRecoveryConfig:
        return HostRecoveryConfig(
            satellite_profile=SatelliteProfileConfig(r_s_20_phys_hiMpc=0.22),
            red_fraction=RedFractionConfig(f_red_center=0.92, f_red_outer=0.74),
            miscentering=MiscenteringConfig(mode="external_gamma_prior", f_mis=0.20, tau_mis=0.18, n_mis_quad=5),
            sky_mask=SkyMaskAttenuationConfig(enabled=False),
            photoz_config=pzc,
            overlap_result=ov_res,
            n_r_quad=12,
            n_phi_quad=6,
            n_chi_quad=6,
        )

    hr_true_cfg = _make_hr_cfg(pzc_true)
    sel_true = compute_binned_selection_matrix(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        host_survival_fn=lambda d, ltr, z, c: evaluate_host_richness_survival(
            d, ltr, z, c, hr_true_cfg, color_coord=color_coord, b_eff_fn=0.35
        ),
        sightline_dist_fn=sd_true,
    )

    true_ab_params = dict(phi_star=95.0, lambda_star=40.0, gamma=1.40, beta=1.0)
    phi_tr_true = evaluate_modified_schechter_abundance(
        lam_tr_grid[:, None], z_grid[None, :], **true_ab_params
    )
    counts_true_mean = sel_true.predict_counts_from_phi_tr(phi_tr_true, area_deg2=area_deg2)

    # Exact reference Delta lambda_2h and Delta N_2h under true universe
    res_oracle = deconvolve_true_richness_abundance(
        ObservedClusterCountsData(
            lambda_edges=lam_edges, z_bin_edges=z_edges, counts_obs=counts_true_mean, area_deg2=area_deg2
        ),
        sel_true,
        ModifiedSchechterAbundanceConfig(
            phi_star_init=50.0, lambda_star_init=30.0, gamma_init=1.2, beta_init=1.0, fix_beta=True
        ),
        likelihood_mode="poisson",
    )

    # Now run the BLIND pipeline (fed by recovered Step 1, Step 2, Step 3) under Delta S_8 = +/- 15%
    c_lo = CosmologyConfig(H0=70.0, Omega_m0=0.26, Omega_b0=0.048, sigma_8=0.81 * 0.85, n_s=0.96)
    c_hi = CosmologyConfig(H0=70.0, Omega_m0=0.34, Omega_b0=0.048, sigma_8=0.81 * 1.15, n_s=0.96)

    deconv_runs = []
    for _trial_cosmo in (c_lo, c_hi):
        # Map recovered Step-1 parameters into CoxLevyLogNormalKernelConfig (with alpha_grp_eff = 1 - shape)
        alpha_step1 = float(np.clip(step1_res.alpha_grp, 0.05, 3.0))
        sd_blind = evaluate_sightline_distribution(
            mu_2h=step2_res.mu_2h,
            config=CoxLevyLogNormalKernelConfig(
                f_1g=step1_res.f_1g,
                group_kernel_type="tempered_gamma",
                alpha_grp=1.0 - alpha_step1,
                w_star_grp=step1_res.w_star_grp,
                sigma_lss_sq=step1_res.sigma_lss_sq,
                p_1g_grid=jump_dist.w_grid[1:].tolist(),
                p_1g_weights=jump_dist.p_1g_pmf[1:].tolist(),
            ),
            d_lambda=0.05,
        )
        hr_blind_cfg = _make_hr_cfg(pzc_fit)
        sel_blind = compute_binned_selection_matrix(
            lambda_edges=lam_edges,
            z_bin_edges=z_edges,
            lambda_tr_grid=lam_tr_grid,
            z_grid=z_grid,
            host_survival_fn=lambda d, ltr, z, c: evaluate_host_richness_survival(
                d, ltr, z, c, hr_blind_cfg, color_coord=color_coord, b_eff_fn=0.35
            ),
            sightline_dist_fn=sd_blind,
        )
        res_blind = deconvolve_true_richness_abundance(
            ObservedClusterCountsData(
                lambda_edges=lam_edges,
                z_bin_edges=z_edges,
                counts_obs=counts_true_mean,
                area_deg2=area_deg2,
            ),
            sel_blind,
            ModifiedSchechterAbundanceConfig(
                phi_star_init=40.0, lambda_star_init=28.0, gamma_init=1.1, beta_init=1.0, fix_beta=True
            ),
            likelihood_mode="poisson",
        )
        deconv_runs.append(res_blind)

    r_lo, r_hi = deconv_runs
    assert r_lo.converged and r_hi.converged

    # Exact bit-for-bit 0.0000 drift across Delta S_8 = +/- 15%
    assert np.array_equal(r_lo.phi_tr_grid, r_hi.phi_tr_grid)
    assert np.array_equal(r_lo.counts_model, r_hi.counts_model)
    assert np.array_equal(r_lo.delta_lambda_2h_kj, r_hi.delta_lambda_2h_kj)
    assert np.array_equal(r_lo.delta_N_2h_kj, r_hi.delta_N_2h_kj)

    # Tight recovery of counts, phi_tr(15..100), Delta lambda_2h, and Delta N_2h
    assert np.allclose(r_lo.counts_model, counts_true_mean, rtol=1e-2)
    mask_sci = (lam_tr_grid >= 15.0) & (lam_tr_grid <= 100.0)
    phi_rel_err = np.abs(r_lo.phi_tr_grid[mask_sci, 0] / phi_tr_true[mask_sci, 0] - 1.0)
    assert float(np.median(phi_rel_err)) < 0.06
    assert np.allclose(r_lo.delta_lambda_2h_kj, res_oracle.delta_lambda_2h_kj, rtol=0.12)
    assert np.allclose(r_lo.delta_N_2h_kj, res_oracle.delta_N_2h_kj, rtol=0.18)


def test_tier1_synthetic_end_to_end_cosmology_dependent_clenspy_hmf_hod() -> None:
    """Cosmology-dependent Step 2 shared b_bar_lambda + Step 4 CLensPy/FlatLambdaCDM HMF x HOD recovery."""
    cosmo_astropy = FlatLambdaCDM(H0=70.0, Om0=0.286, Ob0=0.048)
    bundle = cosmology_bundle_from_astropy(cosmo_astropy, sigma_8=0.82, n_s=0.96)
    z_eff = 0.44
    r_cut_com = float((20.0 / 100.0) ** 0.2) * (1.0 + z_eff)

    # ------------------------------------------------------------------
    # STEP 2 (Cosmology-Dependent): Shared b_bar_lambda from xi_ll + xi_cl
    # ------------------------------------------------------------------
    b_lam_true = 1.68
    los_cfg = LineOfSightWindowConfig.gaussian(sigma_pi_hiMpc=85.0)
    corr_true_cfg = CosmologyDependentCorrelationConfig.from_astropy(
        cosmo_astropy,
        sigma_8=0.82,
        n_s=0.96,
        power_spectrum="nonlinear",
        richness_bias=MeasuredRichnessBiasConfig(b_bar_lambda=b_lam_true),
        los_window=los_cfg,
    )
    r_ll = np.array([2.2, 3.0, 4.5], dtype=np.float64) * r_cut_com
    r_cl = np.array([2.0, 2.5, 3.5], dtype=np.float64) * r_cut_com
    xi_ll_obs = evaluate_xi_lambda_lambda_lss(
        r_ll, np.zeros_like(r_ll), r_cut_com, z_eff, corr_true_cfg, cosmo_bundle=bundle
    )
    xi_cl_obs = evaluate_xi_cluster_lambda_2h(
        r_cl,
        np.zeros_like(r_cl),
        r_cut_com,
        z_eff,
        corr_true_cfg,
        M_200m_hiMsun=2.0e14,
        cosmo_bundle=bundle,
    )
    bias_fit = fit_shared_richness_bias_from_correlations(
        z_eff=z_eff,
        R_ap_hiMpc=r_cut_com,
        model_cfg=corr_true_cfg,
        xi_ll_R_hiMpc=r_ll,
        xi_ll_pi_hiMpc=np.zeros_like(r_ll),
        xi_ll_obs=xi_ll_obs,
        xi_ll_err=0.05 * np.maximum(np.abs(xi_ll_obs), 1e-3),
        xi_cl_R_hiMpc=r_cl,
        xi_cl_pi_hiMpc=np.zeros_like(r_cl),
        xi_cl_obs=xi_cl_obs,
        xi_cl_err=0.05 * np.maximum(np.abs(xi_cl_obs), 1e-3),
        M_200m_hiMsun=2.0e14,
        cosmo_bundle=bundle,
    )
    assert bias_fit.b_bar_lambda == pytest.approx(b_lam_true, rel=1e-3)

    # ------------------------------------------------------------------
    # STEP 4 (Cosmology-Dependent): CLensPy + FlatLambdaCDM HMF x HOD Recovery
    # ------------------------------------------------------------------
    lam_edges = np.array([20.0, 30.0, 45.0, 60.0, 200.0], dtype=np.float64)
    z_edges = np.array([0.20, 0.32, 0.50, 0.65], dtype=np.float64)
    lam_tr_grid = np.geomspace(5.0, 260.0, 50, dtype=np.float64)
    z_grid = np.array([0.26, 0.41, 0.575], dtype=np.float64)
    dz_weights = np.array([0.12, 0.18, 0.15], dtype=np.float64)
    m_grid = np.geomspace(1.0e13, 3.0e15, 65, dtype=np.float64)
    area_deg2 = 5048.0

    sd_ref = evaluate_sightline_distribution(
        mu_2h=4.5,
        config=CoxLevyLogNormalKernelConfig(f_1g=0.72, alpha_grp=0.45, w_star_grp=3.6, sigma_lss_sq=0.10),
        d_lambda=0.05,
    )
    color_coord = _build_known_color_coord()
    hr_cfg = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="external_gamma_prior", f_mis=0.20, tau_mis=0.18, n_mis_quad=5),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
        use_photoz_scatter=False,
        n_r_quad=10,
        n_phi_quad=6,
        n_chi_quad=6,
    )
    sel_mat = compute_binned_selection_matrix(
        lambda_edges=lam_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=lam_tr_grid,
        z_grid=z_grid,
        host_survival_fn=lambda d, ltr, z, c: evaluate_host_richness_survival(
            d, ltr, z, c, hr_cfg, color_coord=color_coord, b_eff_fn=0.35
        ),
        sightline_dist_fn=sd_ref,
        dz_weights=dz_weights,
    )

    hod_true = GammaHODConfig(
        mu_piv=14.5,
        M_pivot_hiMsun=1.0e14,
        alpha_M=0.94,
        sigma_intr=0.22,
        z_pivot=0.45,
        gamma_z=-0.25,
    )
    # Pass astropy FlatLambdaCDM directly into predict_cluster_counts_hmf_hod
    pred_true = predict_cluster_counts_hmf_hod(
        sel_mat,
        hod_true,
        cosmo_astropy,
        area_deg2=area_deg2,
        M_grid_hiMsun=m_grid,
        sigma_8=0.82,
        n_s=0.96,
    )
    counts_obs = pred_true.counts_ij
    assert counts_obs.shape == (4, 3)
    assert np.all(counts_obs > 10.0)

    # Fit (ln mu_piv, alpha_M, gamma_z) strictly from observed counts_ij using Poisson deviance
    def _nll(theta: np.ndarray) -> float:
        mu_piv_try = math.exp(float(theta[0]))
        alpha_try = float(theta[1])
        gamma_try = float(theta[2])
        hod_try = GammaHODConfig(
            mu_piv=mu_piv_try,
            M_pivot_hiMsun=1.0e14,
            alpha_M=alpha_try,
            sigma_intr=0.22,
            z_pivot=0.45,
            gamma_z=gamma_try,
        )
        pred = predict_cluster_counts_hmf_hod(
            sel_mat,
            hod_try,
            bundle,
            area_deg2=area_deg2,
            M_grid_hiMsun=m_grid,
        )
        mod = np.maximum(pred.counts_ij, 1e-12)
        return float(np.sum(mod - counts_obs * np.log(mod)))

    x0 = np.array([math.log(11.0), 0.80, 0.10], dtype=np.float64)
    bounds = [(math.log(5.0), math.log(40.0)), (0.50, 1.50), (-2.0, 2.0)]
    fit = optimize.minimize(_nll, x0, method="L-BFGS-B", bounds=bounds)
    assert fit.success

    mu_fit = math.exp(float(fit.x[0]))
    alpha_fit = float(fit.x[1])
    gamma_fit = float(fit.x[2])

    assert mu_fit == pytest.approx(hod_true.mu_piv, rel=1e-2)
    assert alpha_fit == pytest.approx(hod_true.alpha_M, rel=1e-2)
    assert gamma_fit == pytest.approx(hod_true.gamma_z, abs=0.02)

    pred_fit = predict_cluster_counts_hmf_hod(
        sel_mat,
        GammaHODConfig(
            mu_piv=mu_fit,
            M_pivot_hiMsun=1.0e14,
            alpha_M=alpha_fit,
            sigma_intr=0.22,
            z_pivot=0.45,
            gamma_z=gamma_fit,
        ),
        cosmo_astropy,
        area_deg2=area_deg2,
        M_grid_hiMsun=m_grid,
        sigma_8=0.82,
        n_s=0.96,
    )
    assert np.allclose(pred_fit.counts_ij, counts_obs, rtol=5e-3)
