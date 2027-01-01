"""Unit tests for Fisher color-stretch s(z), Student-t photo-z kernel, and analytic Delta s overlap."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from pydantic import ValidationError

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.selection.neighbor_overlap import (
    ExpPLClusteringParams,
    NeighborOverlapConfig,
    color_overlap_attenuation,
    compute_neighbor_overlap_loss_distribution,
    nfw_in_disc_overlap_fraction,
    two_disc_overlap_fraction,
)
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchConfig,
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
    PhotoZColorStretchKernel,
    fit_photoz_kernel_from_specz,
    make_band_error_interpolator,
    photoz_quadrature_nodes,
    redshift_bin_selection_probability,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig


def _build_synthetic_color_coord() -> ColorStretchCoordinate:
    """Build a smooth synthetic 3-color (g, r, i, z) Fisher color-stretch coordinate."""

    def c0_fn(z: float) -> np.ndarray:
        return np.array(
            [
                0.85 + 1.65 * z - 0.55 * z * z,
                0.35 + 0.95 * z + 0.25 * z * z,
                0.22 + 0.45 * z + 0.30 * z * z,
            ],
            dtype=np.float64,
        )

    def slope_fn(z: float) -> np.ndarray:
        return np.array([-0.035 - 0.02 * z, -0.012, -0.008], dtype=np.float64)

    def cov_rs_fn(z: float) -> np.ndarray:
        sd = np.array([0.045 + 0.02 * z, 0.030 + 0.01 * z, 0.025 + 0.01 * z], dtype=np.float64)
        corr = np.array([[1.0, 0.35, 0.20], [0.35, 1.0, 0.30], [0.20, 0.30, 1.0]], dtype=np.float64)
        return np.outer(sd, sd) * corr

    def mstar_fn(z: float) -> float:
        return 16.5 + 5.0 * math.log10(max(z, 0.05) / 0.15) + 1.2 * z

    def band_err_fn(band_mags: np.ndarray) -> np.ndarray:
        return 0.01 + 0.006 * np.exp(0.35 * (band_mags - 19.5))

    cfg = ColorStretchConfig(z_min=0.10, z_max=0.90, z_ref=0.10, n_grid=201, gl_order=4)
    return ColorStretchCoordinate.from_model_callables(
        c0_fn=c0_fn,
        slope_fn=slope_fn,
        cov_rs_fn=cov_rs_fn,
        mstar_fn=mstar_fn,
        band_err_fn=band_err_fn,
        config=cfg,
    )


def _synthetic_phi_obs(lam: np.ndarray) -> np.ndarray:
    """Smooth realistic observed candidate abundance dn/dln(lambda) in (h^-1 Mpc)^-3."""
    lam_a = np.asarray(lam, dtype=np.float64)
    return 1.8e-4 * np.power(lam_a / 20.0, -1.85) * np.exp(-lam_a / 65.0)


def test_color_stretch_roundtrip_and_monotonicity() -> None:
    cc = _build_synthetic_color_coord()
    assert float(cc.s_of_z(0.10)) == pytest.approx(0.0, abs=1e-12)

    z_test = np.linspace(0.10, 0.90, 161, dtype=np.float64)
    s_test = cc.s_of_z(z_test)
    assert np.all(np.diff(s_test) > 0.0)
    assert np.all(cc.sigma_c_of_z(z_test) > 0.0)

    z_rec = cc.z_of_s(s_test)
    max_err = float(np.max(np.abs(z_rec - z_test)))
    assert max_err < 1e-6

    # Check antisymmetry and consistency of delta_s.
    ds_ab = cc.delta_s(0.45, 0.30)
    ds_ba = cc.delta_s(0.30, 0.45)
    assert float(ds_ab) > 0.0
    assert float(ds_ab + ds_ba) == pytest.approx(0.0, abs=1e-12)


def test_color_stretch_exact_analytic_constant_sigma_and_parfile_io(tmp_path: Path) -> None:
    # Exact constant sigma_c test via from_model_callables:
    # c0(z) = [2 z], slope = [0], C_RS = [[0.04^2]], band_err = [0, 0] -> sigma_c = 0.02 exactly.
    cc_const = ColorStretchCoordinate.from_model_callables(
        c0_fn=lambda z: np.array([2.0 * z], dtype=np.float64),
        slope_fn=lambda z: np.array([0.0], dtype=np.float64),
        cov_rs_fn=lambda z: np.array([[0.04**2]], dtype=np.float64),
        mstar_fn=lambda z: 19.0,
        band_err_fn=lambda m: np.zeros(2, dtype=np.float64),
        config=ColorStretchConfig(z_min=0.10, z_max=0.60, z_ref=0.10, n_grid=51, gl_order=4),
    )
    z_chk = np.array([0.10, 0.25, 0.40, 0.60])
    np.testing.assert_allclose(cc_const.sigma_c_of_z(z_chk), 0.02, rtol=1e-6)
    np.testing.assert_allclose(cc_const.s_of_z(z_chk), (z_chk - 0.10) / 0.02, rtol=1e-6)

    # Verify rank-1 tilt term sigma_{m_ref}^2 s_RS s_RS^T increases sigma_c when slope != 0.
    cc_slope = ColorStretchCoordinate.from_model_callables(
        c0_fn=lambda z: np.array([2.0 * z], dtype=np.float64),
        slope_fn=lambda z: np.array([-0.5], dtype=np.float64),
        cov_rs_fn=lambda z: np.array([[0.04**2]], dtype=np.float64),
        mstar_fn=lambda z: 19.0,
        band_err_fn=lambda m: np.array([0.0, 0.06], dtype=np.float64),
        config=ColorStretchConfig(z_min=0.10, z_max=0.60, z_ref=0.10, n_grid=31, gl_order=4),
    )
    # C_col = 0.04^2 + 0.06^2 + 0.06^2 * (-0.5)^2 = 0.0016 + 0.0036 + 0.0009 = 0.0061
    expected_sig = math.sqrt(0.0061) / 2.0
    np.testing.assert_allclose(cc_slope.sigma_c_of_z(0.35), expected_sig, rtol=1e-5)

    # Write a minimal synthetic redMaPPer parfile + mstar FITS and load via from_redmapper_parfile.
    z_ms = np.linspace(0.05, 0.95, 19)
    m_ms = 16.5 + 4.5 * z_ms
    mstar_path = tmp_path / "mstar_test.fit"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="Z", format="D", array=z_ms),
            fits.Column(name="MSTAR", format="D", array=m_ms),
        ]
    ).writeto(mstar_path)

    z_col = np.linspace(0.10, 0.90, 9)
    cov_z = np.array([0.10, 0.40, 0.70, 0.95])
    sig_334 = np.zeros((3, 3, 4), dtype=np.float64)
    for k in range(4):
        sig_334[:, :, k] = np.array([[0.04, 0.3, 0.2], [0.3, 0.03, 0.25], [0.2, 0.25, 0.025]])

    par_path = tmp_path / "pars_test.fit"
    par_cols = [
        fits.Column(name="PIVOTMAG_Z", format="9D", array=np.array([z_col])),
        fits.Column(name="PIVOTMAG", format="9D", array=np.array([17.0 + 4.0 * z_col])),
        fits.Column(name="COVMAT_Z", format="4D", array=np.array([cov_z])),
        fits.Column(name="SIGMA", format="36D", dim="(4,3,3)", array=np.array([sig_334])),
        fits.Column(name="Z00", format="9D", array=np.array([z_col])),
        fits.Column(name="C00", format="9D", array=np.array([0.9 + 1.4 * z_col])),
        fits.Column(name="ZS00", format="9D", array=np.array([z_col])),
        fits.Column(name="SLOPE00", format="9D", array=np.array([np.full_like(z_col, -0.03)])),
        fits.Column(name="Z01", format="9D", array=np.array([z_col])),
        fits.Column(name="C01", format="9D", array=np.array([0.4 + 0.9 * z_col])),
        fits.Column(name="ZS01", format="9D", array=np.array([z_col])),
        fits.Column(name="SLOPE01", format="9D", array=np.array([np.full_like(z_col, -0.01)])),
        fits.Column(name="Z02", format="9D", array=np.array([z_col])),
        fits.Column(name="C02", format="9D", array=np.array([0.2 + 0.6 * z_col])),
        fits.Column(name="ZS02", format="9D", array=np.array([z_col])),
        fits.Column(name="SLOPE02", format="9D", array=np.array([np.full_like(z_col, -0.008)])),
    ]
    fits.BinTableHDU.from_columns(par_cols).writeto(par_path)

    err_mag = np.linspace(15.0, 25.0, 21, dtype=np.float64)
    err_tab = np.vstack([0.01 + 0.005 * np.exp(0.3 * (err_mag - 19.0)) for _ in range(4)])
    err_fn = make_band_error_interpolator(err_mag, err_tab)

    cc_fits = ColorStretchCoordinate.from_redmapper_parfile(
        par_path,
        mstar_path,
        err_fn,
        config=ColorStretchConfig(z_min=0.10, z_max=0.90, z_ref=0.10, n_grid=81),
    )
    assert np.all(np.diff(cc_fits.s_grid) > 0.0)
    z_chk2 = np.linspace(0.15, 0.85, 25)
    assert float(np.max(np.abs(cc_fits.z_of_s(cc_fits.s_of_z(z_chk2)) - z_chk2))) < 1e-8


def test_redshift_bin_selection_partition_of_unity_and_quadrature() -> None:
    cc = _build_synthetic_color_coord()
    pz_cfg = PhotoZColorStretchConfig(mu_s=-0.02, sigma_s_20=0.24, gamma_s=-0.35, nu_t=4.5, n_quad=17)
    kernel = PhotoZColorStretchKernel(color_coord=cc, config=pz_cfg)

    z_eval = np.linspace(0.20, 0.70, 51)
    lam_eval = 35.0
    bin_edges = [-math.inf, 0.20, 0.35, 0.50, 0.65, math.inf]
    total_prob = np.zeros_like(z_eval)
    for zlo, zhi in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        s_j = redshift_bin_selection_probability(z_eval, lam_eval, zlo, zhi, cc, pz_cfg)
        assert np.all(s_j >= 0.0) and np.all(s_j <= 1.0)
        total_prob += s_j
    np.testing.assert_allclose(total_prob, 1.0, atol=1e-12)

    # Check finite adjacent bins covering well beyond +/- 10 sigma_s around z=0.45 sum to ~1.
    finite_edges = [0.10, 0.30, 0.40, 0.50, 0.60, 0.85]
    p_mid = sum(
        float(kernel.redshift_bin_selection(0.45, 35.0, zlo, zhi))
        for zlo, zhi in zip(finite_edges[:-1], finite_edges[1:], strict=True)
    )
    assert p_mid == pytest.approx(1.0, abs=1e-4)

    # Check photoz_quadrature_nodes normalization and mean shift.
    dz_q, w_q = photoz_quadrature_nodes(30.0, 0.45, cc, pz_cfg)
    assert dz_q.shape == (17,)
    assert float(np.sum(w_q)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(w_q > 0.0)
    mean_ds = float(np.sum(w_q * cc.delta_s(0.45 + dz_q, 0.45)))
    assert mean_ds == pytest.approx(pz_cfg.mu_s, abs=1e-3)


def test_fit_photoz_kernel_from_specz_synthetic_recovery() -> None:
    cc = _build_synthetic_color_coord()
    rng = np.random.default_rng(20270303)
    n_spec = 2500

    true_mu = -0.04
    true_sig20 = 0.26
    true_gamma = -0.40
    true_nu = 4.5

    z_spec = rng.uniform(0.18, 0.72, size=n_spec)
    lam_obs = np.exp(rng.uniform(math.log(10.0), math.log(120.0), size=n_spec))
    sig_i = true_sig20 * np.power(lam_obs / 20.0, true_gamma)
    ds_draw = true_mu + sig_i * rng.standard_t(df=true_nu, size=n_spec)
    z_lam = cc.z_of_s(cc.s_of_z(z_spec) + ds_draw)

    fitted = fit_photoz_kernel_from_specz(z_spec, z_lam, lam_obs, cc)
    assert abs(fitted.mu_s - true_mu) < 0.02
    assert abs(fitted.sigma_s_20 - true_sig20) < 0.025
    assert abs(fitted.gamma_s - true_gamma) < 0.05
    assert abs(fitted.nu_t - true_nu) < 1.2


def test_two_disc_and_nfw_in_disc_analytic_limits() -> None:
    # Equal discs: R_b = 0 -> 1.0, R_b = R_h = R_n -> 2/3 - sqrt(3)/(2*pi), R_b >= 2*R_h -> 0.0.
    r_h = 0.85
    r_vals = np.array([0.0, r_h, 2.0 * r_h, 3.0 * r_h])
    ov_eq = two_disc_overlap_fraction(r_vals, r_h, r_h)
    assert float(ov_eq[0]) == pytest.approx(1.0, abs=1e-12)
    assert float(ov_eq[1]) == pytest.approx(2.0 / 3.0 - math.sqrt(3.0) / (2.0 * math.pi), abs=1e-10)
    assert float(ov_eq[2]) == pytest.approx(0.0, abs=1e-12)
    assert float(ov_eq[3]) == pytest.approx(0.0, abs=1e-12)

    # Concentric smaller disc: R_n = 0.5 * R_h -> area fraction = 0.25 at R_b = 0.
    assert float(two_disc_overlap_fraction(0.0, 1.0, 0.5)) == pytest.approx(0.25, abs=1e-12)
    assert float(two_disc_overlap_fraction(1.5, 1.0, 0.5)) == pytest.approx(0.0, abs=1e-12)

    # Projected NFW-in-disc overlap: bounded in [0, 1], monotonically non-increasing, exact limits.
    rb_grid = np.linspace(0.0, 2.5, 40)
    f_nfw = nfw_in_disc_overlap_fraction(rb_grid, r_s=0.20, r_trunc=1.0, R_n=0.80, f_bcg=0.05)
    assert np.all(f_nfw >= 0.0) and np.all(f_nfw <= 1.0)
    assert np.all(np.diff(f_nfw) <= 1e-10)
    assert float(f_nfw[-1]) == pytest.approx(0.0, abs=1e-12)
    assert float(nfw_in_disc_overlap_fraction(0.0, r_s=0.20, r_trunc=0.80, R_n=1.00, f_bcg=0.05)) == pytest.approx(
        1.0, abs=1e-10
    )

    # Color overlap attenuation sanity checks.
    ds_grid = np.linspace(0.0, 4.5, 10)
    g_perc = color_overlap_attenuation(
        ds_grid, lambda_host=25.0, lambda_neighbor=40.0, u_host=0.5, u_neighbor=0.5, b_eff_of_chi2=0.35, mode="percolation"
    )
    g_p2 = color_overlap_attenuation(
        ds_grid, lambda_host=25.0, lambda_neighbor=40.0, u_host=0.5, u_neighbor=0.5, b_eff_of_chi2=0.35, mode="pass2"
    )
    g_none = color_overlap_attenuation(
        ds_grid, lambda_host=25.0, lambda_neighbor=40.0, u_host=0.5, u_neighbor=0.5, b_eff_of_chi2=0.35, mode="none"
    )
    assert np.all((g_perc >= 0.0) & (g_perc <= 1.0))
    assert np.all((g_p2 >= 0.0) & (g_p2 <= 1.0))
    assert g_perc[0] > g_perc[-1]
    assert g_p2[0] > g_p2[-1]
    np.testing.assert_array_equal(g_none, np.zeros_like(ds_grid))


def test_neighbor_overlap_modes_speed_and_zero_cosmology_drift() -> None:
    cc = _build_synthetic_color_coord()
    lam_hosts = np.array([10.0, 20.0, 35.0, 60.0], dtype=np.float64)
    exppl = ExpPLClusteringParams(amplitude=0.55, gamma=1.80)

    # 1. Mode "none": exact delta at L = 0.
    res_none = compute_neighbor_overlap_loss_distribution(
        z=0.44,
        lambda_host_grid=lam_hosts,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=cc,
        config=NeighborOverlapConfig(mode="none", clustering_mode="cosmology_free_exppl"),
    )
    np.testing.assert_array_equal(res_none.pmf_1h[:, 0], np.ones_like(lam_hosts))
    np.testing.assert_array_equal(res_none.pmf_1h[:, 1:], np.zeros((lam_hosts.size, res_none.L_grid.size - 1)))
    np.testing.assert_array_equal(res_none.Q_2h_mean, np.ones_like(lam_hosts))
    np.testing.assert_array_equal(res_none.mean_loss_1h, np.zeros_like(lam_hosts))

    # 2. Mode "percolation" vs "pass2": runtime < 0.5 s and percolation < pass2 loss for rich hosts.
    t0 = time.perf_counter()
    res_perc = compute_neighbor_overlap_loss_distribution(
        z=0.44,
        lambda_host_grid=lam_hosts,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=cc,
        config=NeighborOverlapConfig(mode="percolation", clustering_mode="cosmology_free_exppl"),
        exppl_params=exppl,
    )
    dt_perc = time.perf_counter() - t0
    assert dt_perc < 0.5

    t1 = time.perf_counter()
    res_p2 = compute_neighbor_overlap_loss_distribution(
        z=0.44,
        lambda_host_grid=lam_hosts,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=cc,
        config=NeighborOverlapConfig(mode="pass2", clustering_mode="cosmology_free_exppl"),
        exppl_params=exppl,
    )
    dt_p2 = time.perf_counter() - t1
    assert dt_p2 < 0.5

    np.testing.assert_allclose(np.sum(res_perc.pmf_1h, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.sum(res_p2.pmf_1h, axis=1), 1.0, atol=1e-6)
    assert np.all((res_perc.Q_2h_mean > 0.0) & (res_perc.Q_2h_mean <= 1.0))
    assert np.all((res_p2.Q_2h_mean > 0.0) & (res_p2.Q_2h_mean <= 1.0))

    # For rich hosts (lambda_h >= 35), rank-ordered percolation loses strictly less than symmetric pass2.
    assert float(res_perc.mean_loss_1h[2]) < float(res_p2.mean_loss_1h[2])
    assert float(res_perc.mean_loss_1h[3]) < float(res_p2.mean_loss_1h[3])
    assert np.all(res_perc.r_self_pass2 == 1.0)
    assert np.all(res_p2.r_self_pass2 < 1.0)

    # 3. Zero cosmology drift in cosmology_free_exppl mode even when different CosmologyBundles are supplied.
    bundle_a = get_cosmology_bundle(CosmologyConfig(H0=70.0, Omega_m0=0.28, sigma_8=0.78))
    bundle_b = get_cosmology_bundle(CosmologyConfig(H0=67.0, Omega_m0=0.33, sigma_8=0.88))
    res_exppl_a = compute_neighbor_overlap_loss_distribution(
        z=0.44,
        lambda_host_grid=lam_hosts,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=cc,
        config=NeighborOverlapConfig(mode="percolation", clustering_mode="cosmology_free_exppl"),
        exppl_params=exppl,
        cosmology_bundle=bundle_a,
    )
    res_exppl_b = compute_neighbor_overlap_loss_distribution(
        z=0.44,
        lambda_host_grid=lam_hosts,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=cc,
        config=NeighborOverlapConfig(mode="percolation", clustering_mode="cosmology_free_exppl"),
        exppl_params=exppl,
        cosmology_bundle=bundle_b,
    )
    np.testing.assert_array_equal(res_exppl_a.pmf_1h, res_exppl_b.pmf_1h)
    np.testing.assert_array_equal(res_exppl_a.Q_2h_mean, res_exppl_b.Q_2h_mean)
    np.testing.assert_array_equal(res_exppl_a.mean_loss_1h, res_exppl_b.mean_loss_1h)

    # 4. Cosmology-dependent CLensPy backend runs cleanly and produces valid normalized PMFs.
    res_cl = compute_neighbor_overlap_loss_distribution(
        z=0.44,
        lambda_host_grid=lam_hosts,
        phi_obs_dndlnlam_dV=_synthetic_phi_obs,
        color_coord=cc,
        config=NeighborOverlapConfig(mode="percolation", clustering_mode="cosmology_dependent"),
        cosmology_bundle=bundle_a,
    )
    np.testing.assert_allclose(np.sum(res_cl.pmf_1h, axis=1), 1.0, atol=1e-6)
    assert np.all((res_cl.Q_2h_mean > 0.0) & (res_cl.Q_2h_mean <= 1.0))
    assert float(res_cl.mean_loss_1h[0]) > float(res_cl.mean_loss_1h[-1])


def test_extra_forbid_blind_validation() -> None:
    with pytest.raises(ValidationError):
        ColorStretchConfig(z_min=0.1, z_max=0.9, truth_redshift=0.4)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        PhotoZColorStretchConfig(sigma_s_20=0.2, mock_hod_scatter=0.15)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        NeighborOverlapConfig(mode="percolation", pass2_temp_alpha=0.30)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ExpPLClusteringParams(amplitude=0.55, m200m_true=1e14)  # type: ignore[call-arg]

    cc = _build_synthetic_color_coord()
    with pytest.raises(ValueError, match="cosmology_bundle is required"):
        compute_neighbor_overlap_loss_distribution(
            z=0.44,
            lambda_host_grid=np.array([20.0]),
            phi_obs_dndlnlam_dV=_synthetic_phi_obs,
            color_coord=cc,
            config=NeighborOverlapConfig(mode="percolation", clustering_mode="cosmology_dependent"),
            cosmology_bundle=None,
        )
