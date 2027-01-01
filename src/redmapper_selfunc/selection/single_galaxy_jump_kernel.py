"""Zero-parameter blind single-galaxy richness jump distribution p_1g(w).

Computes the fixed-aperture single-galaxy richness jump probability mass function
p_1g(w | z_lo, z_hi; lambda_cut), its moments, and its 1D FFT compound-Poisson
characteristic exponent directly from redMaPPer's blind calibration products
(red-sequence parameters and background surface density table) without simulation
halo labels or free parameters.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass
from scipy.special import erf, gamma

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.survey.aperture import R_lambda_hiMpc
from redmapper_selfunc.utils.run_config import CosmologyConfig
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

_ARRAY_CFG = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

_NFW_NORM_COEFFS: tuple[float, ...] = (
    1.65169,
    -0.547850,
    0.138202,
    -0.0719021,
    -0.0158241,
    -0.000854985,
)


class RedmapperConfigLike(Protocol):
    """Minimal structural protocol for a redMaPPer configuration object."""

    rsig: float
    chisq_max: float
    limmag_catalog: float
    lval_reference: float


class RedSequenceParLike(Protocol):
    """Minimal structural protocol for a redMaPPer ``RedSequenceColorPar`` table."""

    alpha: float
    ncol: int
    lumnorm: Any

    def mstar(self, z: float) -> float:
        """Return characteristic magnitude m*(z)."""

    def lumrefmagindex(self, maxmag: float) -> int:
        """Return index into ``lumnorm`` for reference cutoff magnitude ``maxmag``."""

    def zindex(self, z: float) -> int:
        """Return redshift index into ``lumnorm`` for redshift ``z``."""


class RedmapperBackgroundLike(Protocol):
    """Minimal structural protocol for a redMaPPer ``Background`` table."""

    def sigma_g_lookup(self, z: float, chisq: FloatArray, refmag: FloatArray) -> FloatArray:
        """Return background surface density Sigma_g(z, chi^2, m_z) in deg^-2 mag^-1 d(chi^2)^-1."""


class SingleGalaxyJumpConfig(BaseModel):
    """Validated quadrature and matched-filter settings for p_1g(w).

    Attributes:
        n_z_nodes: Number of Gauss-Legendre quadrature nodes across [z_lo, z_hi).
        n_r_nodes: Number of uniform physical radial nodes on [1e-4, R_cut + 5 r_sigma].
        n_mag_nodes: Number of uniform apparent-magnitude nodes across the Schechter window.
        n_chi_log: Number of log-spaced chi^2 edges on [1e-3, 1.0].
        n_chi_lin: Number of linear chi^2 edges on [1.0, chisq_max].
        dw: Uniform richness grid spacing Delta w for the 1D FFT PMF p_1g[n].
        w_min: Minimum visible single-galaxy membership weight included in p_1g(w).
        chisq_max: Upper red-sequence color chi^2 integration bound.
        n_colors: Number of red-sequence color degrees of freedom N_col.
        alpha_lum: Faint-end Schechter luminosity-function slope alpha_lum.
        lval_reference: Luminosity threshold L_ref in units of L_* (sets m_max).
        rsig_hiMpc: Physical radial boundary taper width r_sigma in h^-1 Mpc.
        limmag_catalog: Survey catalog limiting magnitude m_lim in the reference band.
        r_scale_hiMpc: Physical NFW filter scale radius r_s in h^-1 Mpc.
        r_core_hiMpc: Physical NFW flat-core radius r_core in h^-1 Mpc.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    n_z_nodes: int = Field(default=10, ge=2, le=128)
    n_r_nodes: int = Field(default=80, ge=8, le=1024)
    n_mag_nodes: int = Field(default=44, ge=8, le=512)
    n_chi_log: int = Field(default=16, ge=4, le=256)
    n_chi_lin: int = Field(default=48, ge=4, le=512)
    dw: float = Field(default=0.05, gt=0.0, le=0.5)
    w_min: float = Field(default=1e-3, ge=0.0, lt=1.0)
    chisq_max: float = Field(default=20.0, gt=1.0)
    n_colors: int = Field(default=3, ge=1, le=12)
    alpha_lum: float = Field(default=-1.0, gt=-3.0, lt=2.0)
    lval_reference: float = Field(default=0.2, gt=0.0, le=5.0)
    rsig_hiMpc: float = Field(default=0.05, gt=0.0, le=1.0)
    limmag_catalog: float = Field(default=23.56, gt=10.0, lt=35.0)
    r_scale_hiMpc: float = Field(default=0.15, gt=0.0, le=2.0)
    r_core_hiMpc: float = Field(default=0.10, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_filter_radii(self) -> SingleGalaxyJumpConfig:
        if self.r_core_hiMpc >= self.r_scale_hiMpc:
            raise ValueError(
                f"r_core_hiMpc ({self.r_core_hiMpc}) must be strictly smaller than "
                f"r_scale_hiMpc ({self.r_scale_hiMpc})"
            )
        return self


@dataclass(config=_ARRAY_CFG)
class SingleGalaxyJumpDistribution:
    """Blind single-galaxy richness jump PMF p_1g(w) and derived moments.

    Attributes:
        lambda_cut: Fixed selection threshold richness defining R_cut.
        R_cut_hiMpc: Physical threshold aperture radius R_cut in h^-1 Mpc.
        z_lo: Lower edge of the redshift slice (inclusive).
        z_hi: Upper edge of the redshift slice (exclusive).
        dw: Uniform richness grid spacing Delta w of the PMF.
        w_grid: Discrete jump-weight centers w_n = n * dw, shape ``(n_bins,)``.
        p_1g_pmf: Normalized jump PMF with ``p_1g_pmf[0] == 0``, shape ``(n_bins,)``.
        mean_w: First raw jump moment ``<w>_1g`` on ``w_grid``.
        mean_w2: Second raw jump moment ``<w^2>_1g`` on ``w_grid``.
        mean_w3: Third raw jump moment ``<w^3>_1g`` on ``w_grid``.
        w_eff_1g: Effective single-galaxy weight ``<w^2>_1g / <w>_1g``.
        m3_over_m1_1g: Third-to-first jump moment ratio ``<w^3>_1g / <w>_1g``.
        n_bkg_expected: Expected visible background galaxy count N_bkg (w >= w_min).
        z_nodes: Gauss-Legendre redshift quadrature nodes in [z_lo, z_hi), shape ``(n_z_nodes,)``.
        mean_lambda_by_znode: Expected aperture richness integral at each z_node, shape ``(n_z_nodes,)``.
    """

    lambda_cut: float
    R_cut_hiMpc: float
    z_lo: float
    z_hi: float
    dw: float
    w_grid: FloatArray
    p_1g_pmf: FloatArray
    mean_w: float
    mean_w2: float
    mean_w3: float
    w_eff_1g: float
    m3_over_m1_1g: float
    n_bkg_expected: float
    z_nodes: FloatArray
    mean_lambda_by_znode: FloatArray


def redmapper_radial_taper(
    R_hiMpc: FloatArray | float,
    R_cut_hiMpc: float,
    rsig_hiMpc: float = 0.05,
) -> FloatArray:
    """Evaluate redMaPPer's smooth radial aperture boundary taper theta_r(R).

    Args:
        R_hiMpc: Physical projected radius R in h^-1 Mpc.
        R_cut_hiMpc: Physical aperture cutoff radius R_cut in h^-1 Mpc.
        rsig_hiMpc: Physical radial smoothing scale r_sigma in h^-1 Mpc.

    Returns:
        Smooth radial taper theta_r(R) in [0, 1].
    """
    if rsig_hiMpc <= 0.0:
        raise ValueError(f"rsig_hiMpc must be positive, got {rsig_hiMpc}")
    r_arr = np.asarray(R_hiMpc, dtype=np.float64)
    return np.asarray(
        0.5 * (1.0 + erf((float(R_cut_hiMpc) - r_arr) / (math.sqrt(2.0) * float(rsig_hiMpc)))),
        dtype=np.float64,
    )


def redmapper_nfw_aperture_norm(R_cut_hiMpc: float) -> float:
    """Evaluate redMaPPer's polynomial aperture normalization n_NFW(R_cut).

    Args:
        R_cut_hiMpc: Physical aperture cutoff radius R_cut in h^-1 Mpc.

    Returns:
        Normalization factor n_NFW(R_cut) matching redMaPPer's projected NFW filter.
    """
    if R_cut_hiMpc <= 0.0:
        raise ValueError(f"R_cut_hiMpc must be positive, got {R_cut_hiMpc}")
    lrl = math.log(float(R_cut_hiMpc))
    poly = sum(c * (lrl**p) for p, c in enumerate(_NFW_NORM_COEFFS))
    return float(math.exp(poly))


def redmapper_nfw_radial_filter(
    R_hiMpc: FloatArray | float,
    R_cut_hiMpc: float,
    *,
    r_scale_hiMpc: float = 0.15,
    r_core_hiMpc: float = 0.10,
) -> FloatArray:
    """Evaluate redMaPPer's normalized projected NFW radial filter Sigma_NFW(R | R_cut).

    Matches ``redmapper.utilities.nfw_pdf(R, rscale, corer) * n_NFW(R_cut)`` in
    physical h^-1 Mpc coordinates with a flat inner core inside ``r_core_hiMpc``.

    Args:
        R_hiMpc: Physical projected radius R in h^-1 Mpc.
        R_cut_hiMpc: Physical aperture cutoff radius R_cut in h^-1 Mpc.
        r_scale_hiMpc: Physical NFW scale radius r_s in h^-1 Mpc.
        r_core_hiMpc: Physical flat-core radius r_core in h^-1 Mpc.

    Returns:
        Normalized projected NFW radial density Sigma_NFW(R | R_cut) in h^2 Mpc^-2.
    """
    if r_scale_hiMpc <= 0.0 or r_core_hiMpc <= 0.0 or r_core_hiMpc >= r_scale_hiMpc:
        raise ValueError(
            f"Require 0 < r_core_hiMpc < r_scale_hiMpc, got ({r_core_hiMpc}, {r_scale_hiMpc})"
        )
    r_arr = np.asarray(R_hiMpc, dtype=np.float64)
    xscale = r_arr / float(r_scale_hiMpc)
    corex = float(r_core_hiMpc) / float(r_scale_hiMpc)
    sig = np.zeros_like(xscale, dtype=np.float64)

    low = xscale < corex
    mid = (xscale >= corex) & (xscale <= 0.999)
    high = (xscale >= 1.001) & (xscale < 10.0 / float(r_scale_hiMpc))
    other = (xscale > 0.999) & (xscale < 1.001)

    if np.any(low):
        arg = math.sqrt((1.0 - corex) / (1.0 + corex))
        pre = 2.0 / math.sqrt(1.0 - corex * corex)
        front = 1.0 / (corex * corex - 1.0)
        sig[low] = front * (1.0 - pre * 0.5 * math.log((1.0 + arg) / (1.0 - arg)))

    if np.any(mid):
        xm = xscale[mid]
        arg_m = np.sqrt((1.0 - xm) / (1.0 + xm))
        pre_m = 2.0 / np.sqrt(1.0 - xm * xm)
        front_m = 1.0 / (xm * xm - 1.0)
        sig[mid] = front_m * (1.0 - pre_m * 0.5 * np.log((1.0 + arg_m) / (1.0 - arg_m)))

    if np.any(high):
        xh = xscale[high]
        arg_h = np.sqrt((xh - 1.0) / (xh + 1.0))
        pre_h = 2.0 / np.sqrt(xh * xh - 1.0)
        front_h = 1.0 / (xh * xh - 1.0)
        sig[high] = front_h * (1.0 - pre_h * np.arctan(arg_h))

    if np.any(other):
        xlo, xhi = 0.999, 1.001
        arglo = math.sqrt((1.0 - xlo) / (1.0 + xlo))
        arghi = math.sqrt((xhi - 1.0) / (xhi + 1.0))
        tlo = (1.0 / (xlo * xlo - 1.0)) * (
            1.0 - (2.0 / math.sqrt(1.0 - xlo * xlo)) * 0.5 * math.log((1.0 + arglo) / (1.0 - arglo))
        )
        thi = (1.0 / (xhi * xhi - 1.0)) * (1.0 - (2.0 / math.sqrt(xhi * xhi - 1.0)) * math.atan(arghi))
        sig[other] = 0.5 * (tlo + thi)

    return np.asarray(sig * redmapper_nfw_aperture_norm(R_cut_hiMpc), dtype=np.float64)


def redmapper_schechter_luminosity_filter(
    m_z: FloatArray | float,
    m_star: float,
    alpha_lum: float = -1.0,
    lum_norm: float = 1.0,
) -> FloatArray:
    """Evaluate redMaPPer's normalized Schechter luminosity filter phi(m_z | z).

    Args:
        m_z: Reference-band apparent magnitude(s).
        m_star: Characteristic magnitude m*(z).
        alpha_lum: Faint-end Schechter slope alpha_lum.
        lum_norm: Luminosity normalization integral N_lum(z) from the red-sequence table.

    Returns:
        Normalized Schechter luminosity filter phi(m_z | z) in mag^-1.
    """
    if lum_norm <= 0.0:
        raise ValueError(f"lum_norm must be positive, got {lum_norm}")
    dm = float(m_star) - np.asarray(m_z, dtype=np.float64)
    raw = np.power(10.0, 0.4 * (float(alpha_lum) + 1.0) * dm) * np.exp(-np.power(10.0, 0.4 * dm))
    return np.asarray(raw / float(lum_norm), dtype=np.float64)


def redmapper_luminosity_taper(
    m_z: FloatArray | float,
    m_err: FloatArray | float,
    max_mag: float,
    limmag_catalog: float,
) -> FloatArray:
    """Evaluate redMaPPer's smooth luminosity and survey-depth completeness taper theta_i(m_z).

    Matches ``redmapper.utilities.calc_theta_i``.

    Args:
        m_z: Reference-band apparent magnitude(s).
        m_err: Photometric magnitude uncertainty sigma_m(m_z).
        max_mag: Luminosity-threshold magnitude m_max(z) = m*(z) - 2.5 log10(L_ref).
        limmag_catalog: Catalog limiting magnitude m_lim.

    Returns:
        Completeness weight theta_i(m_z) in [0, 1].
    """
    mag = np.asarray(m_z, dtype=np.float64)
    err = np.maximum(np.asarray(m_err, dtype=np.float64), 1e-6)
    eff_lim = float(np.clip(float(max_mag), 0.0, float(limmag_catalog)))
    dmag = eff_lim - mag
    smooth = dmag < 5.0 * err
    theta_i = np.where(smooth, 0.5 * (1.0 + erf(dmag / (math.sqrt(2.0) * err))), 1.0)
    return np.asarray(np.where(mag > float(limmag_catalog), 0.0, theta_i), dtype=np.float64)


def redmapper_color_chisq_density(
    chisq: FloatArray | float,
    n_colors: int = 3,
) -> FloatArray:
    """Evaluate the chi^2 probability density rho(chi^2 | N_col) for red-sequence colors.

    Args:
        chisq: Red-sequence color distance chi^2.
        n_colors: Number of color degrees of freedom N_col.

    Returns:
        Probability density rho(chi^2 | N_col) (zero for chi^2 <= 0).
    """
    if n_colors < 1:
        raise ValueError(f"n_colors must be >= 1, got {n_colors}")
    chi = np.asarray(chisq, dtype=np.float64)
    half_k = 0.5 * float(n_colors)
    norm = 1.0 / ((2.0**half_k) * float(gamma(half_k)))
    pos = chi > 0.0
    safe_chi = np.where(pos, chi, 1.0)
    pdf = norm * np.power(safe_chi, half_k - 1.0) * np.exp(-0.5 * safe_chi)
    return np.asarray(np.where(pos, pdf, 0.0), dtype=np.float64)


def single_galaxy_membership_weight(
    lambda_cut: float,
    u_signal: FloatArray | float,
    b_phys: FloatArray | float,
    theta_r: FloatArray | float,
    theta_i: FloatArray | float,
) -> FloatArray:
    """Compute redMaPPer single-galaxy richness weight w = p_mem * theta_r * theta_i.

    Safely zeroes out membership probability wherever ``b_phys`` is non-finite
    (such as ``+inf`` sentinels from redMaPPer's ``sigma_g_lookup``) or negative.

    Args:
        lambda_cut: Fixed selection threshold richness.
        u_signal: 3D cluster-member signal density u(R, m_z, chi^2).
        b_phys: Physical background density b(m_z, chi^2, z) in h^2 Mpc^-2 mag^-1 d(chi^2)^-1.
        theta_r: Radial boundary taper theta_r(R).
        theta_i: Luminosity/depth completeness taper theta_i(m_z).

    Returns:
        Effective richness weight w(R, m_z, chi^2) in [0, 1].
    """
    if lambda_cut <= 0.0:
        raise ValueError(f"lambda_cut must be positive, got {lambda_cut}")
    u_arr = np.maximum(np.asarray(u_signal, dtype=np.float64), 0.0)
    b_arr = np.asarray(b_phys, dtype=np.float64)
    valid_b = np.isfinite(b_arr) & (b_arr >= 0.0)
    b_safe = np.where(valid_b, b_arr, 0.0)
    lu = float(lambda_cut) * u_arr
    denom = lu + b_safe
    p_mem = np.where(valid_b & (denom > 0.0), lu / np.maximum(denom, 1e-30), 0.0)
    t_r = np.clip(np.asarray(theta_r, dtype=np.float64), 0.0, 1.0)
    t_i = np.clip(np.asarray(theta_i, dtype=np.float64), 0.0, 1.0)
    return np.asarray(p_mem * t_r * t_i, dtype=np.float64)


def _approx_mag_error(m_nodes: FloatArray, limmag_catalog: float) -> FloatArray:
    """Smooth survey-depth photometric error model matching Buzzard/DES Y3 calibration."""
    return np.asarray(
        0.015 * np.exp(0.45 * np.maximum(m_nodes - (float(limmag_catalog) - 2.5), 0.0)),
        dtype=np.float64,
    )


def _build_chi2_quadrature(config: SingleGalaxyJumpConfig) -> tuple[FloatArray, FloatArray]:
    """Build hybrid log + linear chi^2 midpoints and bin widths on [1e-3, chisq_max]."""
    chi_edges = np.concatenate(
        [
            np.geomspace(1e-3, 1.0, config.n_chi_log),
            np.linspace(1.0, config.chisq_max, config.n_chi_lin)[1:],
        ]
    )
    return 0.5 * (chi_edges[:-1] + chi_edges[1:]), np.diff(chi_edges)


def _build_weight_grid(dw: float) -> tuple[FloatArray, FloatArray]:
    """Build uniform 1D FFT jump-weight bin centers and edges with bin 0 at w = 0."""
    n_bins = int(round(1.0 / dw)) + 2
    w_grid = np.arange(n_bins, dtype=np.float64) * dw
    edges_w = np.empty(n_bins + 1, dtype=np.float64)
    edges_w[0] = 0.0
    edges_w[1:] = (np.arange(n_bins, dtype=np.float64) + 0.5) * dw
    return w_grid, edges_w


def _resolve_z_quadrature(
    z_lo: float,
    z_hi: float,
    n_z_nodes: int,
    z_pdf: Callable[[FloatArray], FloatArray] | None,
) -> tuple[FloatArray, FloatArray]:
    """Return Gauss-Legendre redshift nodes and normalized slice weights summing to 1."""
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_z_nodes)
    z_nodes = 0.5 * (z_hi - z_lo) * gl_x + 0.5 * (z_lo + z_hi)
    z_wts = 0.5 * gl_w
    if z_pdf is not None:
        p_vals = np.asarray(z_pdf(z_nodes), dtype=np.float64)
        if np.any(~np.isfinite(p_vals)) or np.any(p_vals < 0.0):
            raise ValueError("z_pdf must return finite non-negative densities on [z_lo, z_hi)")
        z_wts = z_wts * p_vals
        norm = float(np.sum(z_wts))
        if norm <= 0.0:
            raise ValueError("z_pdf integrates to zero on [z_lo, z_hi)")
        z_wts = z_wts / norm
    return np.asarray(z_nodes, dtype=np.float64), np.asarray(z_wts, dtype=np.float64)


@timed
def compute_single_galaxy_jump_distribution(
    lambda_cut: float,
    z_lo: float,
    z_hi: float,
    *,
    m_star_fn: Callable[[float], float],
    lum_norm_fn: Callable[[float, float], float],
    sigma_g_deg2_fn: Callable[[float, FloatArray, FloatArray], FloatArray],
    da_hiMpc_fn: Callable[[float], float] | None = None,
    cosmology_config: CosmologyConfig | None = None,
    config: SingleGalaxyJumpConfig | None = None,
    mag_err_fn: Callable[[FloatArray], FloatArray] | None = None,
    z_pdf: Callable[[FloatArray], FloatArray] | None = None,
) -> SingleGalaxyJumpDistribution:
    """Compute the strictly blind single-galaxy jump distribution p_1g(w).

    Pushes the survey background surface density Sigma_g(z, chi^2, m_z) through
    redMaPPer's matched-filter membership weight w(R, m_z, chi^2) at fixed
    physical threshold aperture R_cut = 1.0 h^-1 Mpc (lambda_cut / 100)^0.2.

    Args:
        lambda_cut: Fixed selection richness threshold setting R_cut.
        z_lo: Lower redshift bound of the slice (inclusive).
        z_hi: Upper redshift bound of the slice (exclusive).
        m_star_fn: Callable ``m_star(z) -> float`` returning characteristic magnitude m*(z).
        lum_norm_fn: Callable ``lum_norm(z, max_mag) -> float`` returning Schechter norm N_lum(z).
        sigma_g_deg2_fn: Callable ``sigma_g(z, chisq_flat, m_z_flat) -> FloatArray`` in
            deg^-2 mag^-1 d(chi^2)^-1.
        da_hiMpc_fn: Optional angular diameter distance callable D_A(z) in physical h^-1 Mpc.
            Defaults to ``CLensPy`` via ``get_cosmology_bundle(cosmology_config).da_hiMpc``.
        cosmology_config: Cosmological parameters used when ``da_hiMpc_fn`` is ``None``.
        config: Validated ``SingleGalaxyJumpConfig`` quadrature and filter settings.
        mag_err_fn: Optional photometric magnitude error callable ``sigma_m(m_z)``.
        z_pdf: Optional redshift probability density p(z) on [z_lo, z_hi). Defaults to uniform.

    Returns:
        A ``SingleGalaxyJumpDistribution`` containing the normalized PMF ``p_1g_pmf``,
        moments, expected background count, and per-node mean richness.

    Raises:
        ValueError: If ``lambda_cut <= 0``, ``z_lo < 0``, ``z_hi <= z_lo``, or zero visible
            background weight is accumulated.
    """
    if lambda_cut <= 0.0:
        raise ValueError(f"lambda_cut must be positive, got {lambda_cut}")
    if z_lo < 0.0 or z_hi <= z_lo:
        raise ValueError(f"Require 0 <= z_lo < z_hi, got [{z_lo}, {z_hi})")

    cfg = SingleGalaxyJumpConfig() if config is None else config
    if da_hiMpc_fn is None:
        bundle = get_cosmology_bundle(CosmologyConfig() if cosmology_config is None else cosmology_config)

        def _clenspy_da(z_val: float) -> float:
            return float(bundle.da_hiMpc(z_val))

        da_eval: Callable[[float], float] = _clenspy_da
    else:
        da_eval = da_hiMpc_fn

    r_cut = float(R_lambda_hiMpc(float(lambda_cut), 0.0))
    r_max = r_cut + 5.0 * cfg.rsig_hiMpc
    r_nodes = np.linspace(1e-4, r_max, cfg.n_r_nodes, dtype=np.float64)
    dr = float(r_nodes[1] - r_nodes[0])
    u_r = redmapper_nfw_radial_filter(
        r_nodes, r_cut, r_scale_hiMpc=cfg.r_scale_hiMpc, r_core_hiMpc=cfg.r_core_hiMpc
    )
    theta_r = redmapper_radial_taper(r_nodes, r_cut, cfg.rsig_hiMpc)

    chi_m, dchi_m = _build_chi2_quadrature(cfg)
    rho_c = redmapper_color_chisq_density(chi_m, cfg.n_colors)
    w_grid, edges_w = _build_weight_grid(cfg.dw)
    z_nodes, z_wts = _resolve_z_quadrature(z_lo, z_hi, cfg.n_z_nodes, z_pdf)

    pmf_acc = np.zeros_like(w_grid, dtype=np.float64)
    mean_lambda_by_znode = np.zeros(cfg.n_z_nodes, dtype=np.float64)
    n_bkg_expected = 0.0

    for jz in range(cfg.n_z_nodes):
        zv = float(z_nodes[jz])
        zw = float(z_wts[jz])
        m_star = float(m_star_fn(zv))
        max_mag = float(m_star - 2.5 * math.log10(cfg.lval_reference))
        lum_norm = float(lum_norm_fn(zv, max_mag))
        da_val = float(da_eval(zv))
        if not math.isfinite(da_val) or da_val <= 0.0:
            raise ValueError(f"da_hiMpc_fn({zv}) returned invalid distance {da_val}")
        mpc_scale = math.radians(1.0) * da_val

        m_nodes = np.linspace(max(m_star - 3.5, 12.2), max_mag + 0.35, cfg.n_mag_nodes, dtype=np.float64)
        dm = float(m_nodes[1] - m_nodes[0])
        m_err = (
            _approx_mag_error(m_nodes, cfg.limmag_catalog)
            if mag_err_fn is None
            else np.asarray(mag_err_fn(m_nodes), dtype=np.float64)
        )
        theta_i = redmapper_luminosity_taper(m_nodes, m_err, max_mag, cfg.limmag_catalog)
        phi_m = redmapper_schechter_luminosity_filter(m_nodes, m_star, cfg.alpha_lum, lum_norm)

        mm_2d = np.broadcast_to(m_nodes[:, None], (cfg.n_mag_nodes, chi_m.size))
        cc_2d = np.broadcast_to(chi_m[None, :], (cfg.n_mag_nodes, chi_m.size))
        sigma_g = np.asarray(
            sigma_g_deg2_fn(zv, cc_2d.ravel(), mm_2d.ravel()), dtype=np.float64
        ).reshape(mm_2d.shape)

        valid_b = np.isfinite(sigma_g) & (sigma_g >= 0.0)
        b_clean = np.where(valid_b, sigma_g / (mpc_scale * mpc_scale), 0.0)
        b_for_weight = np.where(valid_b, b_clean, np.nan)

        u_3d = u_r[:, None, None] * (phi_m[:, None] * rho_c[None, :])[None, :, :]
        w_3d = single_galaxy_membership_weight(
            lambda_cut=lambda_cut,
            u_signal=u_3d,
            b_phys=b_for_weight[None, :, :],
            theta_r=theta_r[:, None, None],
            theta_i=theta_i[None, :, None],
        )
        dN_bkg = (2.0 * math.pi * r_nodes * dr)[:, None, None] * (b_clean * dm * dchi_m[None, :])[None, :, :]
        mean_lambda_by_znode[jz] = float(np.sum(dN_bkg * w_3d))

        vis = (w_3d >= cfg.w_min) & (dN_bkg > 0.0)
        if np.any(vis):
            vals = w_3d[vis]
            wts = dN_bkg[vis] * zw
            n_bkg_expected += float(np.sum(wts))
            h_z, _ = np.histogram(vals, bins=edges_w, weights=wts)
            h_z[1] += h_z[0]
            h_z[0] = 0.0
            pmf_acc += h_z

    pmf_sum = float(np.sum(pmf_acc))
    if pmf_sum <= 0.0 or n_bkg_expected <= 0.0:
        raise ValueError(
            f"Zero visible background weight accumulated on z in [{z_lo}, {z_hi}) "
            f"for lambda_cut={lambda_cut}"
        )

    p_1g_pmf = pmf_acc / pmf_sum
    p_1g_pmf[0] = 0.0

    mean_w = float(np.sum(p_1g_pmf * w_grid))
    mean_w2 = float(np.sum(p_1g_pmf * (w_grid**2)))
    mean_w3 = float(np.sum(p_1g_pmf * (w_grid**3)))
    w_eff_1g = mean_w2 / max(mean_w, 1e-30)
    m3_over_m1_1g = mean_w3 / max(mean_w, 1e-30)

    return SingleGalaxyJumpDistribution(
        lambda_cut=float(lambda_cut),
        R_cut_hiMpc=r_cut,
        z_lo=float(z_lo),
        z_hi=float(z_hi),
        dw=float(cfg.dw),
        w_grid=w_grid,
        p_1g_pmf=p_1g_pmf,
        mean_w=mean_w,
        mean_w2=mean_w2,
        mean_w3=mean_w3,
        w_eff_1g=w_eff_1g,
        m3_over_m1_1g=m3_over_m1_1g,
        n_bkg_expected=float(n_bkg_expected),
        z_nodes=z_nodes,
        mean_lambda_by_znode=mean_lambda_by_znode,
    )


@timed
def compute_single_galaxy_jump_distribution_from_redmapper(
    cfg: RedmapperConfigLike,
    zredstr: RedSequenceParLike,
    bkg: RedmapperBackgroundLike,
    lambda_cut: float,
    z_lo: float,
    z_hi: float,
    *,
    config: SingleGalaxyJumpConfig | None = None,
    cosmology_config: CosmologyConfig | None = None,
    use_redmapper_cosmo: bool = False,
    z_pdf: Callable[[FloatArray], FloatArray] | None = None,
) -> SingleGalaxyJumpDistribution:
    """Convenience wrapper building p_1g(w) directly from live redMaPPer objects.

    Reads ``rsig``, ``chisq_max``, ``limmag_catalog``, ``lval_reference``,
    ``zredstr.alpha``, and ``zredstr.ncol`` from ``cfg`` and ``zredstr`` unless an
    explicit ``SingleGalaxyJumpConfig`` is supplied.

    Args:
        cfg: Live redMaPPer ``Configuration`` (or compatible protocol object).
        zredstr: Live redMaPPer ``RedSequenceColorPar`` (or compatible protocol object).
        bkg: Live redMaPPer ``Background`` (or compatible protocol object).
        lambda_cut: Fixed selection richness threshold setting R_cut.
        z_lo: Lower redshift bound of the slice (inclusive).
        z_hi: Upper redshift bound of the slice (exclusive).
        config: Optional ``SingleGalaxyJumpConfig`` overriding quadrature or filter defaults.
        cosmology_config: Cosmology config for ``CLensPy`` D_A(z) when ``use_redmapper_cosmo``
            is ``False``.
        use_redmapper_cosmo: If ``True``, call ``cfg.cosmo.Da(0, z)`` instead of ``CLensPy``.
        z_pdf: Optional redshift probability density p(z) on [z_lo, z_hi).

    Returns:
        A ``SingleGalaxyJumpDistribution`` computed strictly from redMaPPer calibration data.
    """
    jump_cfg = (
        SingleGalaxyJumpConfig(
            rsig_hiMpc=float(cfg.rsig),
            chisq_max=float(cfg.chisq_max),
            limmag_catalog=float(cfg.limmag_catalog),
            lval_reference=float(cfg.lval_reference),
            alpha_lum=float(zredstr.alpha),
            n_colors=int(zredstr.ncol),
        )
        if config is None
        else config
    )

    def _m_star(z_val: float) -> float:
        return float(zredstr.mstar(z_val))

    def _lum_norm(z_val: float, max_mag: float) -> float:
        return float(zredstr.lumnorm[zredstr.lumrefmagindex(max_mag), zredstr.zindex(z_val)])

    def _sigma_g(z_val: float, chi_flat: FloatArray, mag_flat: FloatArray) -> FloatArray:
        return np.asarray(bkg.sigma_g_lookup(z_val, chi_flat, mag_flat), dtype=np.float64)

    da_fn: Callable[[float], float] | None = None
    if use_redmapper_cosmo:
        cosmo_obj = getattr(cfg, "cosmo", None)
        if cosmo_obj is None:
            raise ValueError("use_redmapper_cosmo=True requires cfg.cosmo with Da(0, z)")

        def _rm_da(z_val: float) -> float:
            return float(cosmo_obj.Da(0, z_val))

        da_fn = _rm_da

    return compute_single_galaxy_jump_distribution(
        lambda_cut=lambda_cut,
        z_lo=z_lo,
        z_hi=z_hi,
        m_star_fn=_m_star,
        lum_norm_fn=_lum_norm,
        sigma_g_deg2_fn=_sigma_g,
        da_hiMpc_fn=da_fn,
        cosmology_config=cosmology_config,
        config=jump_cfg,
        z_pdf=z_pdf,
    )


def single_galaxy_moments(
    jump_dist: SingleGalaxyJumpDistribution,
    lambda_rnd_1g: float,
) -> tuple[float, float, float]:
    """Return single-galaxy compound-Poisson mean, variance, and third central moment.

    Evaluates ``(mean_1g, var_1g, mu3_1g)`` corresponding to
    ``(lambda_{rnd,1g}, <lambda_rnd, lambda_rnd>_1g, mu_{3,1g}(lambda_rnd))``.

    Args:
        jump_dist: Precomputed ``SingleGalaxyJumpDistribution``.
        lambda_rnd_1g: Mean single-galaxy random-sky richness f_1g * lambda_rnd.

    Returns:
        Tuple ``(mean_1g, var_1g, mu3_1g)``.
    """
    if lambda_rnd_1g < 0.0:
        raise ValueError(f"lambda_rnd_1g must be non-negative, got {lambda_rnd_1g}")
    lam_1g = float(lambda_rnd_1g)
    return (
        lam_1g,
        lam_1g * jump_dist.w_eff_1g,
        lam_1g * jump_dist.m3_over_m1_1g,
    )


def single_galaxy_characteristic_exponent(
    jump_dist: SingleGalaxyJumpDistribution,
    lambda_rnd_1g: float,
    n_fft: int,
) -> ComplexArray:
    """Return the exact 1D FFT log-characteristic function N_1g * [p_hat_1g(omega) - 1].

    Args:
        jump_dist: Precomputed ``SingleGalaxyJumpDistribution``.
        lambda_rnd_1g: Mean single-galaxy random-sky richness f_1g * lambda_rnd.
        n_fft: Full 1D FFT grid length (must be even and >= ``len(jump_dist.p_1g_pmf)``).

    Returns:
        Complex log-characteristic exponent array of shape ``(n_fft // 2 + 1,)`` ready
        for ``np.fft.irfft(np.exp(psi), n=n_fft)``.
    """
    if lambda_rnd_1g < 0.0:
        raise ValueError(f"lambda_rnd_1g must be non-negative, got {lambda_rnd_1g}")
    n_pmf = int(jump_dist.p_1g_pmf.size)
    if n_fft < n_pmf or n_fft < 2 or (n_fft % 2) != 0:
        raise ValueError(f"n_fft must be an even integer >= {n_pmf}, got {n_fft}")

    pmf_pad = np.zeros(n_fft, dtype=np.float64)
    pmf_pad[:n_pmf] = jump_dist.p_1g_pmf
    n_bar_1g = float(lambda_rnd_1g) / max(jump_dist.mean_w, 1e-30)
    return np.asarray(n_bar_1g * (np.fft.rfft(pmf_pad) - 1.0), dtype=np.complex128)
