"""Unit tests for the blind single-galaxy richness jump distribution p_1g(w)."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.selection import (
    SingleGalaxyJumpConfig,
    SingleGalaxyJumpDistribution,
    compute_single_galaxy_jump_distribution,
    compute_single_galaxy_jump_distribution_from_redmapper,
    redmapper_color_chisq_density,
    redmapper_luminosity_taper,
    redmapper_nfw_aperture_norm,
    redmapper_nfw_radial_filter,
    redmapper_radial_taper,
    redmapper_schechter_luminosity_filter,
    single_galaxy_characteristic_exponent,
    single_galaxy_membership_weight,
    single_galaxy_moments,
)
from redmapper_selfunc.survey.red_sequence import des_y3_mstar_z
from redmapper_selfunc.utils.run_config import CosmologyConfig

FloatArray = NDArray[np.float64]


def _synthetic_m_star(z: float) -> float:
    return float(des_y3_mstar_z(z))


def _synthetic_lum_norm(z: float, max_mag: float) -> float:
    m_star = _synthetic_m_star(z)
    m_grid = np.linspace(max(m_star - 4.0, 12.0), max_mag, 400, dtype=np.float64)
    raw = redmapper_schechter_luminosity_filter(m_grid, m_star=m_star, alpha_lum=-1.0, lum_norm=1.0)
    return float(np.trapezoid(raw, m_grid))


def _synthetic_sigma_g(z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
    """Smooth analytic survey-like background density in deg^-2 mag^-1 d(chi^2)^-1."""
    m_star = _synthetic_m_star(z)
    mag_term = 18.0 * np.power(10.0, 0.36 * np.clip(refmag - m_star, -3.5, 3.0))
    chi_term = 0.25 + 0.08 * np.sqrt(np.maximum(chisq, 0.0))
    return np.asarray(mag_term * chi_term, dtype=np.float64)


def test_config_defaults_and_validation() -> None:
    cfg = SingleGalaxyJumpConfig()
    assert cfg.n_z_nodes == 10
    assert cfg.n_r_nodes == 80
    assert cfg.n_mag_nodes == 44
    assert cfg.n_chi_log == 16
    assert cfg.n_chi_lin == 48
    assert cfg.dw == 0.05
    assert cfg.w_min == 1e-3
    assert cfg.chisq_max == 20.0
    assert cfg.n_colors == 3
    assert cfg.alpha_lum == -1.0
    assert cfg.lval_reference == 0.2
    assert cfg.rsig_hiMpc == 0.05
    assert cfg.limmag_catalog == 23.56

    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(n_z_nodes=1)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(dw=0.0)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(w_min=-0.01)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(w_min=1.0)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(chisq_max=0.5)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(n_colors=0)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(rsig_hiMpc=-0.05)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig(r_core_hiMpc=0.20, r_scale_hiMpc=0.15)
    with pytest.raises(ValidationError):
        SingleGalaxyJumpConfig.model_validate({"unknown_option": 123})


def test_filter_parity_with_redmapper_utilities() -> None:
    ru = pytest.importorskip("redmapper.utilities")

    r_cut = float((20.0 / 100.0) ** 0.2)
    r_grid = np.linspace(1e-4, r_cut + 0.25, 120, dtype=np.float64)
    nfw_ours = redmapper_nfw_radial_filter(r_grid, r_cut)
    nfw_rm = ru.nfw_pdf(r_grid) * redmapper_nfw_aperture_norm(r_cut)
    assert np.allclose(nfw_ours, nfw_rm, rtol=1e-13, atol=1e-15)

    m_grid = np.linspace(16.0, 22.5, 80, dtype=np.float64)
    m_star = 19.0
    lum_norm = 0.85
    phi_ours = redmapper_schechter_luminosity_filter(m_grid, m_star, alpha_lum=-1.0, lum_norm=lum_norm)
    phi_rm = ru.schechter_pdf(m_grid, alpha=-1.0, mstar=m_star) / lum_norm
    assert np.allclose(phi_ours, phi_rm, rtol=1e-13, atol=1e-15)

    chi_grid = np.geomspace(1e-3, 20.0, 64, dtype=np.float64)
    assert np.allclose(redmapper_color_chisq_density(chi_grid, 3), ru.chisq_pdf(chi_grid, 3), rtol=1e-13)
    assert float(redmapper_color_chisq_density(0.0, 3)) == 0.0
    assert float(redmapper_color_chisq_density(-1.5, 3)) == 0.0

    m_err = np.full_like(m_grid, 0.08)
    th_ours = redmapper_luminosity_taper(m_grid, m_err, max_mag=20.75, limmag_catalog=22.0)
    th_rm = ru.calc_theta_i(m_grid, m_err, 20.75, 22.0)
    assert np.allclose(th_ours, th_rm, rtol=1e-13, atol=1e-15)

    # Radial taper edge behavior
    tr_mid = float(redmapper_radial_taper(r_cut, r_cut, 0.05))
    assert math.isclose(tr_mid, 0.5, abs_tol=1e-15)
    assert float(redmapper_radial_taper(0.0, r_cut, 0.05)) > 0.999999
    assert float(redmapper_radial_taper(r_cut + 0.5, r_cut, 0.05)) < 1e-6


def test_normalization_and_zero_bin_shift() -> None:
    dist = compute_single_galaxy_jump_distribution(
        lambda_cut=20.0,
        z_lo=0.20,
        z_hi=0.32,
        m_star_fn=_synthetic_m_star,
        lum_norm_fn=_synthetic_lum_norm,
        sigma_g_deg2_fn=_synthetic_sigma_g,
    )
    assert isinstance(dist, SingleGalaxyJumpDistribution)
    assert dist.p_1g_pmf[0] == 0.0
    assert np.all(dist.p_1g_pmf >= 0.0)
    assert math.isclose(float(np.sum(dist.p_1g_pmf)), 1.0, rel_tol=0.0, abs_tol=1e-14)
    assert dist.n_bkg_expected > 0.0
    assert dist.z_nodes.shape == (10,)
    assert dist.mean_lambda_by_znode.shape == (10,)
    assert np.all(dist.mean_lambda_by_znode > 0.0)
    assert math.isclose(dist.w_eff_1g, dist.mean_w2 / dist.mean_w, rel_tol=1e-14)
    assert math.isclose(dist.m3_over_m1_1g, dist.mean_w3 / dist.mean_w, rel_tol=1e-14)

    # Very large background forces all visible weights into (w_min, dw/2) -> shifted strictly into bin 1
    def _huge_bkg(z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
        return np.full_like(refmag, 1.0e5, dtype=np.float64)

    dist_small = compute_single_galaxy_jump_distribution(
        lambda_cut=20.0,
        z_lo=0.25,
        z_hi=0.30,
        m_star_fn=_synthetic_m_star,
        lum_norm_fn=_synthetic_lum_norm,
        sigma_g_deg2_fn=_huge_bkg,
        config=SingleGalaxyJumpConfig(n_z_nodes=4, n_r_nodes=24, n_mag_nodes=20),
    )
    assert dist_small.p_1g_pmf[0] == 0.0
    assert math.isclose(float(dist_small.p_1g_pmf[1]), 1.0, rel_tol=0.0, abs_tol=1e-14)


def test_nonfinite_and_negative_background_sentinel_resilience() -> None:
    u = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    b = np.array([1.0, np.inf, -np.inf, np.nan, -2.5], dtype=np.float64)
    w = single_galaxy_membership_weight(20.0, u, b, theta_r=1.0, theta_i=1.0)
    assert np.all(np.isfinite(w))
    assert math.isclose(float(w[0]), 20.0 / 21.0, rel_tol=1e-14)
    assert np.all(w[1:] == 0.0)

    def _bkg_with_sentinels(z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
        base = _synthetic_sigma_g(z, chisq, refmag)
        m_star = _synthetic_m_star(z)
        out = base.copy()
        out[refmag < m_star - 2.0] = np.inf
        out[(refmag >= m_star - 2.0) & (refmag < m_star - 1.5)] = np.nan
        out[(chisq > 18.0) & (refmag < m_star)] = -10.0
        return out

    def _bkg_zeroed(z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
        raw = _bkg_with_sentinels(z, chisq, refmag)
        return np.where(np.isfinite(raw) & (raw >= 0.0), raw, 0.0)

    cfg = SingleGalaxyJumpConfig(n_z_nodes=5, n_r_nodes=32, n_mag_nodes=24)
    d_sent = compute_single_galaxy_jump_distribution(
        lambda_cut=30.0,
        z_lo=0.38,
        z_hi=0.50,
        m_star_fn=_synthetic_m_star,
        lum_norm_fn=_synthetic_lum_norm,
        sigma_g_deg2_fn=_bkg_with_sentinels,
        config=cfg,
    )
    d_zero = compute_single_galaxy_jump_distribution(
        lambda_cut=30.0,
        z_lo=0.38,
        z_hi=0.50,
        m_star_fn=_synthetic_m_star,
        lum_norm_fn=_synthetic_lum_norm,
        sigma_g_deg2_fn=_bkg_zeroed,
        config=cfg,
    )
    assert np.all(np.isfinite(d_sent.p_1g_pmf))
    assert np.all(np.isfinite(d_sent.mean_lambda_by_znode))
    assert math.isfinite(d_sent.n_bkg_expected)
    assert np.allclose(d_sent.p_1g_pmf, d_zero.p_1g_pmf, rtol=1e-13, atol=1e-15)
    assert math.isclose(d_sent.mean_w, d_zero.mean_w, rel_tol=1e-13)
    assert math.isclose(d_sent.w_eff_1g, d_zero.w_eff_1g, rel_tol=1e-13)
    assert math.isclose(d_sent.n_bkg_expected, d_zero.n_bkg_expected, rel_tol=1e-13)


def test_fft_characteristic_exponent_self_consistency() -> None:
    dist = compute_single_galaxy_jump_distribution(
        lambda_cut=30.0,
        z_lo=0.38,
        z_hi=0.50,
        m_star_fn=_synthetic_m_star,
        lum_norm_fn=_synthetic_lum_norm,
        sigma_g_deg2_fn=_synthetic_sigma_g,
        config=SingleGalaxyJumpConfig(n_z_nodes=6, n_r_nodes=48, n_mag_nodes=32),
    )
    lam_rnd_1g = 4.25
    mean_1g, var_1g, mu3_1g = single_galaxy_moments(dist, lam_rnd_1g)

    n_fft = 4096
    psi = single_galaxy_characteristic_exponent(dist, lam_rnd_1g, n_fft=n_fft)
    assert psi.shape == (n_fft // 2 + 1,)

    pmf = np.fft.irfft(np.exp(psi), n=n_fft)
    lam_grid = np.arange(n_fft, dtype=np.float64) * dist.dw
    assert math.isclose(float(np.sum(pmf)), 1.0, rel_tol=0.0, abs_tol=1e-12)

    fft_mean = float(np.sum(pmf * lam_grid))
    fft_var = float(np.sum(pmf * ((lam_grid - fft_mean) ** 2)))
    fft_mu3 = float(np.sum(pmf * ((lam_grid - fft_mean) ** 3)))

    assert math.isclose(fft_mean, mean_1g, rel_tol=1e-10, abs_tol=1e-12)
    assert math.isclose(fft_var, var_1g, rel_tol=1e-10, abs_tol=1e-12)
    assert math.isclose(fft_mu3, mu3_1g, rel_tol=1e-8, abs_tol=1e-10)

    # Zero rate limit
    assert single_galaxy_moments(dist, 0.0) == (0.0, 0.0, 0.0)
    psi_zero = single_galaxy_characteristic_exponent(dist, 0.0, n_fft=n_fft)
    assert np.all(psi_zero == 0.0)


def test_monotonicity_with_lambda_cut_and_clenspy_da_units() -> None:
    cosmo_cfg = CosmologyConfig(H0=70.0, Omega_m0=0.30, Omega_b0=0.048, sigma_8=0.81, n_s=0.96)
    bundle = get_cosmology_bundle(cosmo_cfg)
    cfg = SingleGalaxyJumpConfig(n_z_nodes=5, n_r_nodes=40, n_mag_nodes=28)

    cuts = [20.0, 30.0, 45.0, 60.0]
    dists = [
        compute_single_galaxy_jump_distribution(
            lambda_cut=cut,
            z_lo=0.20,
            z_hi=0.32,
            m_star_fn=_synthetic_m_star,
            lum_norm_fn=_synthetic_lum_norm,
            sigma_g_deg2_fn=_synthetic_sigma_g,
            cosmology_config=cosmo_cfg,
            config=cfg,
        )
        for cut in cuts
    ]

    assert all(a.R_cut_hiMpc < b.R_cut_hiMpc for a, b in zip(dists[:-1], dists[1:], strict=True))
    assert all(a.mean_w < b.mean_w for a, b in zip(dists[:-1], dists[1:], strict=True))
    assert all(a.w_eff_1g < b.w_eff_1g for a, b in zip(dists[:-1], dists[1:], strict=True))

    # Default CLensPy D_A(z) = chi_hiMpc(z) / (1 + z) matches explicit callable bit-for-bit
    d_explicit = compute_single_galaxy_jump_distribution(
        lambda_cut=20.0,
        z_lo=0.20,
        z_hi=0.32,
        m_star_fn=_synthetic_m_star,
        lum_norm_fn=_synthetic_lum_norm,
        sigma_g_deg2_fn=_synthetic_sigma_g,
        da_hiMpc_fn=lambda z: float(bundle.chi_hiMpc(z)) / (1.0 + z),
        config=cfg,
    )
    assert np.allclose(dists[0].p_1g_pmf, d_explicit.p_1g_pmf, rtol=1e-14, atol=1e-15)
    assert math.isclose(dists[0].w_eff_1g, d_explicit.w_eff_1g, rel_tol=1e-14)

    # Physical unit check: D_A(z=0.30) in h^-1 Mpc for Omega_m=0.30 is ~643.1 h^-1 Mpc
    da_03 = float(bundle.da_hiMpc(0.30))
    assert 635.0 < da_03 < 650.0


@dataclass
class _MockCosmo:
    bundle: Any

    def Da(self, z1: float, z2: float) -> float:
        assert z1 == 0.0
        return float(self.bundle.da_hiMpc(z2))


@dataclass
class _MockRedmapperCfg:
    cosmo: _MockCosmo
    rsig: float = 0.05
    chisq_max: float = 20.0
    limmag_catalog: float = 23.56
    lval_reference: float = 0.2


class _MockRedSequencePar:
    alpha: float = -1.0
    ncol: int = 3

    def __init__(self) -> None:
        self._z_grid = np.linspace(0.15, 0.70, 56, dtype=np.float64)
        self._m_grid = np.linspace(17.0, 23.5, 66, dtype=np.float64)
        self.lumnorm = np.zeros((self._m_grid.size, self._z_grid.size), dtype=np.float64)
        for j, zv in enumerate(self._z_grid):
            for i, mv in enumerate(self._m_grid):
                self.lumnorm[i, j] = _synthetic_lum_norm(float(zv), float(mv))

    def mstar(self, z: float) -> float:
        return _synthetic_m_star(z)

    def zindex(self, z: float) -> int:
        return int(np.argmin(np.abs(self._z_grid - z)))

    def lumrefmagindex(self, maxmag: float) -> int:
        return int(np.argmin(np.abs(self._m_grid - maxmag)))


class _MockBackground:
    def sigma_g_lookup(self, z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
        vals = _synthetic_sigma_g(z, chisq, refmag)
        m_star = _synthetic_m_star(z)
        return np.where(refmag < m_star - 2.2, np.inf, vals)


def test_redmapper_convenience_wrapper() -> None:
    cosmo_cfg = CosmologyConfig(H0=70.0, Omega_m0=0.30, Omega_b0=0.048, sigma_8=0.81, n_s=0.96)
    bundle = get_cosmology_bundle(cosmo_cfg)
    rm_cfg = _MockRedmapperCfg(cosmo=_MockCosmo(bundle=bundle))
    zredstr = _MockRedSequencePar()
    bkg = _MockBackground()

    d_clenspy = compute_single_galaxy_jump_distribution_from_redmapper(
        rm_cfg,
        zredstr,
        bkg,
        lambda_cut=30.0,
        z_lo=0.20,
        z_hi=0.32,
        cosmology_config=cosmo_cfg,
    )
    d_rmcosmo = compute_single_galaxy_jump_distribution_from_redmapper(
        rm_cfg,
        zredstr,
        bkg,
        lambda_cut=30.0,
        z_lo=0.20,
        z_hi=0.32,
        use_redmapper_cosmo=True,
    )
    assert math.isclose(float(np.sum(d_clenspy.p_1g_pmf)), 1.0, abs_tol=1e-14)
    assert d_clenspy.p_1g_pmf[0] == 0.0
    assert np.allclose(d_clenspy.p_1g_pmf, d_rmcosmo.p_1g_pmf, rtol=1e-14, atol=1e-15)
    assert math.isclose(d_clenspy.w_eff_1g, d_rmcosmo.w_eff_1g, rel_tol=1e-14)


def test_layer3_acyclic_imports_only(repo_root: Path) -> None:
    mod_path = repo_root / "src/redmapper_selfunc/selection/single_galaxy_jump_kernel.py"
    tree = ast.parse(mod_path.read_text())
    forbidden = (
        "redmapper_selfunc.richness_field",
        "redmapper_selfunc.drivers",
        "redmapper_selfunc.validation",
        "camb",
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
