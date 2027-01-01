"""Analytic Delta s x (NFW-in-disc / two-disc) neighbor overlap operator.

Implements the blind, zero-parameter neighbor deblending and percolation
operator factorizing each neighboring cluster encounter into:

1. Redshift-invariant shared color-error attenuation ``g_col(Delta s)`` in the
   standalone Fisher color-stretch coordinate ``s(z)``.
2. Projected 3D-truncated NFW-in-disc transverse overlap for host members
   (``lambda_1h``), compounded over ``k = 0, 1, 2, ...`` neighbors via 1D FFT
   Compound-Poisson inversion.
3. Exact closed-form two-disc area overlap for line-of-sight interlopers
   (``lambda_2h``), yielding the 2-halo cross-retention factor ``Q_2h`` and
   first-principles Pass-2 companion self-deblending retention ``r_self``.

Supports three finder resolution modes (``"percolation"``, ``"pass2"``, and
``"none"``) and two encounter-clustering backends: ``"cosmology_free_exppl"``
(which avoids ``P(k)``, ``S_8``, the halo mass function, and halo bias
completely; omitting ``dchi_dz_hiMpc`` uses a fixed flat ``Omega_m0 = 0.30``
geometric conversion, while passing ``dchi_dz_hiMpc`` explicitly removes even
that geometric default) and ``"cosmology_dependent"`` backed by CLensPy.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from clenspy.cosmology import TinkerMassFunction
from clenspy.cosmology.concentration import duffy08
from clenspy.halo import TwoHaloTerm
from numpy.typing import NDArray
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
from scipy import special, stats

from redmapper_selfunc.cosmology.background import CosmologyBundle
from redmapper_selfunc.survey.color_coordinate import ColorStretchCoordinate
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_STRICT_CFG = ConfigDict(extra="forbid", validate_assignment=True)
_ARRAY_CFG = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

_C_KM_S = 299792.458
_RHO_C0_H2 = 2.77536627e11  # h^2 Msun Mpc^-3
_FIDUCIAL_OM0_GEOM = 0.30


@dataclass(config=_STRICT_CFG)
class NeighborOverlapConfig:
    """Configuration for the analytic Delta s neighbor overlap operator.

    Attributes:
        mode: Finder neighbor resolution mode: ``"percolation"`` (richest-first
            multiplicative masking by richer neighbors ``lambda_b > lambda_h``),
            ``"pass2"`` (symmetric competing-template deblending over all neighbors
            ``lambda_b >= lambda_min_neighbor``), or ``"none"`` (isolated baseline).
        clustering_mode: Neighbor encounter clustering backend:
            ``"cosmology_free_exppl"`` (empirical exponentially cut power law avoiding
            ``P(k)``, ``S_8``, HMF, and halo bias; uses a fixed flat ``Omega_m0 = 0.30``
            geometric ``d chi / dz`` conversion unless ``dchi_dz_hiMpc`` is supplied
            explicitly) or ``"cosmology_dependent"`` (CLensPy nonlinear matter
            correlation and abundance-matched Tinker bias).
        lambda_min_neighbor: Minimum candidate neighbor richness ``lambda_b`` included.
        r_excl_factor: Physical 3D halo-exclusion factor multiplying
            ``R_200m(lambda_h) + R_200m(lambda_b)`` in cosmology-dependent mode.
        n_fft: Number of grid points for 1D FFT Compound-Poisson log-loss inversion.
        dL: Log-loss grid spacing ``Delta L`` for ``L = -Delta ln A_lambda >= 0``.
        max_delta_s: Maximum positive color-stretch separation ``|Delta s|`` integrated.
        chisq_max: Red-sequence color chi-squared hard cut (redMaPPer default 20.0).
        n_color_df: Number of red-sequence color degrees of freedom (3 for g-r, r-i, i-z).
        loss_threshold: Minimum single-encounter 1-halo log-loss included in compounding.
        use_aperture_shrinkage_feedback: Whether to apply 3-step 1D fixed-point
            ``R_lambda`` shrinkage feedback on 1-halo Pass-2 losses.
        r_mask_norm_phys_hiMpc: Normalization of physical percolation BCG masking radius
            ``R_mask(lambda_b) = r_0 * (lambda_b / 100)^slope`` in h^-1 Mpc.
        r_mask_slope: Richness power-law slope of the percolation BCG masking radius.
        n_rb_bins: Number of transverse separation bins ``R_b`` over ``[0, 1.75]`` h^-1 Mpc.
        n_ds_bins: Number of positive color-stretch separation bins over ``[0, max_delta_s]``.
        n_color_quad_1d: Quadrature order per dimension for the 2D ``(eps_par, eps_perp^2)``
            shared color-error integral.
    """

    mode: Literal["percolation", "pass2", "none"] = "percolation"
    clustering_mode: Literal["cosmology_free_exppl", "cosmology_dependent"] = "cosmology_free_exppl"
    lambda_min_neighbor: float = Field(default=5.0, gt=0.0)
    r_excl_factor: float = Field(default=0.85, ge=0.0)
    n_fft: int = Field(default=1024, ge=64)
    dL: float = Field(default=0.0025, gt=0.0)
    max_delta_s: float = Field(default=4.5, gt=0.5)
    chisq_max: float = Field(default=20.0, gt=1.0)
    n_color_df: int = Field(default=3, ge=2)
    loss_threshold: float = Field(default=0.015, ge=0.0)
    use_aperture_shrinkage_feedback: bool = True
    r_mask_norm_phys_hiMpc: float = Field(default=1.95, gt=0.0)
    r_mask_slope: float = Field(default=0.45, ge=0.0)
    n_rb_bins: int = Field(default=10, ge=4)
    n_ds_bins: int = Field(default=11, ge=4)
    n_color_quad_1d: int = Field(default=8, ge=4, le=16)


@dataclass(config=_STRICT_CFG)
class ExpPLClusteringParams:
    """Blind cosmology-free exponentially cut power-law encounter clustering parameters.

    Models the 3D candidate-candidate correlation as:

        xi_cc(r | lambda_h, lambda_b) = b_rel(lambda_h) * b_rel(lambda_b)
            * amplitude * (r / r_piv_hiMpc)^(-gamma) * exp(-r / r_cut_hiMpc),

    with ``b_rel(lambda) = bias_norm_at_pivot * (lambda / bias_lambda_pivot)^bias_slope``.

    Attributes:
        amplitude: Normalized correlation amplitude ``A_lambda`` at ``r_piv_hiMpc``.
        gamma: Power-law slope ``gamma`` of the empirical 3D correlation.
        r_piv_hiMpc: Pivot comoving radius ``r_0`` in h^-1 Mpc.
        r_cut_hiMpc: Exponential large-scale cutoff radius ``r_cut`` in h^-1 Mpc.
        bias_lambda_pivot: Richness pivot for the relative bias scaling.
        bias_norm_at_pivot: Relative bias factor at ``bias_lambda_pivot``.
        bias_slope: Power-law richness slope of relative cluster bias.
        r_excl_ap_factor: Physical exclusion multiplier on ``R_lam(lambda_h) + R_lam(lambda_b)``.
    """

    amplitude: float = Field(default=0.55, ge=0.0)
    gamma: float = Field(default=1.80, gt=0.5, lt=3.5)
    r_piv_hiMpc: float = Field(default=10.0, gt=0.1)
    r_cut_hiMpc: float = Field(default=60.0, gt=1.0)
    bias_lambda_pivot: float = Field(default=20.0, gt=0.0)
    bias_norm_at_pivot: float = Field(default=2.0, gt=0.0)
    bias_slope: float = Field(default=0.35, ge=0.0)
    r_excl_ap_factor: float = Field(default=1.05, ge=0.0)


@dataclass(config=_ARRAY_CFG)
class NeighborOverlapResult:
    """Outputs of the analytic Delta s neighbor overlap operator at one redshift.

    Attributes:
        mode: Neighbor resolution mode used (``"percolation"``, ``"pass2"``, or ``"none"``).
        clustering_mode: Encounter clustering backend used.
        z: Redshift at which the operator was evaluated.
        lambda_host_grid: Host richness grid ``lambda_h``, shape ``(n_lam_h,)``.
        lambda_neighbor_grid: Neighbor richness bin midpoints ``lambda_b``, shape ``(n_lam_b,)``.
        L_grid: Compound-Poisson log-loss grid ``L = -Delta ln A_lambda >= 0``, shape ``(n_fft,)``.
        pmf_1h: 1-halo Compound-Poisson log-loss PMF ``P_ov(L | lambda_h, z)``,
            shape ``(n_lam_h, n_fft)``.
        pmf_2h_cross: 2-halo two-disc cross-attenuation log-loss PMF
            ``P_ov,2h(L_2h | lambda_h, z)``, shape ``(n_lam_h, n_fft)``.
        Q_2h_mean: Mean 2-halo cross-retention factor ``<exp(-L_2h)>`` in ``(0, 1]``,
            shape ``(n_lam_h,)``.
        mean_loss_1h: Mean 1-halo log-loss ``<L>`` per host richness, shape ``(n_lam_h,)``.
        expected_neighbors_1h: Expected effective neighbor count contributing to 1-halo loss,
            shape ``(n_lam_h,)``.
        expected_neighbors_2h: Expected effective neighbor count contributing to 2-halo
            cross-attenuation, shape ``(n_lam_h,)``.
        bcg_mask_completeness: BCG completeness ``C_perc-cen(lambda_h, z)`` against richer
            neighbor BCG masking (``1.0`` in ``pass2`` and ``none`` modes), shape ``(n_lam_h,)``.
        r_self_pass2: First-principles Pass-2 companion self-deblending retention
            ``r_self(lambda_h, lambda_b, z)`` (``1.0`` in ``percolation`` and ``none``),
            shape ``(n_lam_h, n_lam_b)``.
    """

    mode: Literal["percolation", "pass2", "none"]
    clustering_mode: Literal["cosmology_free_exppl", "cosmology_dependent"]
    z: float
    lambda_host_grid: FloatArray
    lambda_neighbor_grid: FloatArray
    L_grid: FloatArray
    pmf_1h: FloatArray
    pmf_2h_cross: FloatArray
    Q_2h_mean: FloatArray
    mean_loss_1h: FloatArray
    expected_neighbors_1h: FloatArray
    expected_neighbors_2h: FloatArray
    bcg_mask_completeness: FloatArray
    r_self_pass2: FloatArray


def _r_lam_phys_hiMpc(lam: FloatArray | float) -> FloatArray:
    """Physical redMaPPer richness radius R_lambda(lambda) = (lambda / 100)^0.2 in h^-1 Mpc."""
    return np.asarray(np.power(np.maximum(np.asarray(lam, dtype=np.float64), 1.0) / 100.0, 0.2), dtype=np.float64)


def redmapper_nfw_filter_unnorm(
    r_phys: FloatArray | float,
    *,
    r_core: float = 0.10,
    r_s: float = 0.15,
) -> FloatArray:
    """Evaluate the unnormalized redMaPPer projected NFW radial filter u_r(r).

    Args:
        r_phys: Physical projected radius in h^-1 Mpc.
        r_core: Inner core floor radius in h^-1 Mpc (redMaPPer default 0.10).
        r_s: Filter scale radius in h^-1 Mpc (redMaPPer default 0.15).

    Returns:
        Unnormalized projected NFW filter amplitude matching ``r_phys`` shape.
    """
    r_eff = np.maximum(np.asarray(r_phys, dtype=np.float64), float(r_core))
    x = r_eff / float(r_s)
    lt = x < 0.9999
    gt = x > 1.0001

    x_lt = np.where(lt, x, 0.5)
    sig_lt = (
        1.0
        - (2.0 / np.sqrt(np.maximum(1.0 - x_lt * x_lt, 1e-12)))
        * np.arctanh(np.sqrt(np.maximum((1.0 - x_lt) / (1.0 + x_lt), 0.0)))
    ) / np.minimum(x_lt * x_lt - 1.0, -1e-12)

    x_gt = np.where(gt, x, 2.0)
    sig_gt = (
        1.0
        - (2.0 / np.sqrt(np.maximum(x_gt * x_gt - 1.0, 1e-12)))
        * np.arctan(np.sqrt(np.maximum((x_gt - 1.0) / (x_gt + 1.0), 0.0)))
    ) / np.maximum(x_gt * x_gt - 1.0, 1e-12)

    return np.asarray(np.where(lt, sig_lt, np.where(gt, sig_gt, 1.0 / 3.0)), dtype=np.float64)


def redmapper_nfw_norm(r_lam_phys: FloatArray | float) -> FloatArray:
    """Evaluate redMaPPer's 5th-order polynomial normalization for the NFW radial filter.

    Args:
        r_lam_phys: Physical aperture radius R_lambda in h^-1 Mpc.

    Returns:
        Normalization factor multiplying ``redmapper_nfw_filter_unnorm`` so its
        2D integral inside ``R_lambda`` equals unity.
    """
    lrl = np.log(np.maximum(np.asarray(r_lam_phys, dtype=np.float64), 0.1))
    return np.asarray(
        np.exp(
            1.65169
            - 0.547850 * lrl
            + 0.138202 * lrl**2
            - 0.0719021 * lrl**3
            - 0.0158241 * lrl**4
            - 0.000854985 * lrl**5
        ),
        dtype=np.float64,
    )


def _u_bar_nfw(lam: float) -> float:
    """Characteristic 1-halo radial filter amplitude at 0.42 * R_lambda."""
    rl = float(_r_lam_phys_hiMpc(lam))
    nf = float(redmapper_nfw_norm(rl))
    return float(redmapper_nfw_filter_unnorm(0.42 * rl)) * nf


def _u_bar_disc(lam: float) -> float:
    """Area-weighted mean radial filter amplitude over a uniform disc inside R_lambda."""
    rl = float(_r_lam_phys_hiMpc(lam))
    nf = float(redmapper_nfw_norm(rl))
    gl_u, gl_w = np.polynomial.legendre.leggauss(12)
    r_nodes = 0.5 * rl * (gl_u + 1.0)
    u_vals = redmapper_nfw_filter_unnorm(r_nodes) * nf
    return float(np.sum(gl_w * r_nodes * u_vals) / np.sum(gl_w * r_nodes))


def _circle_arc_overlap_fraction(s: FloatArray, d: FloatArray, r_disc: float) -> FloatArray:
    """Exact fraction of circle of radius s at origin lying inside a disc of radius r_disc at distance d."""
    s_a = np.asarray(s, dtype=np.float64)
    d_a = np.asarray(d, dtype=np.float64)
    shape = np.broadcast(s_a, d_a).shape
    s_b = np.broadcast_to(s_a, shape)
    d_b = np.broadcast_to(d_a, shape)

    out = np.zeros(shape, dtype=np.float64)
    inside = (s_b + d_b) <= r_disc
    outside = np.abs(s_b - d_b) >= r_disc
    mid = (~inside) & (~outside)
    out[inside] = 1.0
    if np.any(mid):
        sm = s_b[mid]
        dm = d_b[mid]
        cos_a = np.clip((sm * sm + dm * dm - r_disc * r_disc) / np.maximum(2.0 * sm * dm, 1e-12), -1.0, 1.0)
        out[mid] = np.arccos(cos_a) / math.pi
    return out


@timed
def two_disc_overlap_fraction(
    R_b: FloatArray | float,
    R_h: float,
    R_n: float,
) -> FloatArray:
    """Exact closed-form area overlap fraction of two discs for sightline interlopers.

    Computes ``p_2discs(R_b; R_h, R_n) = A_lens(R_b; R_h, R_n) / (pi * R_h^2)``,
    the fraction of the host aperture disc (radius ``R_h``) covered by a neighbor
    disc (radius ``R_n``) displaced by transverse separation ``R_b``.

    Args:
        R_b: Transverse separation(s) between host and neighbor centers.
        R_h: Host aperture radius (> 0).
        R_n: Neighbor aperture radius (> 0).

    Returns:
        Area overlap fraction in ``[0, 1]`` matching the shape of ``R_b``.

    Raises:
        ValueError: If ``R_h <= 0`` or ``R_n <= 0``.
    """
    r1 = float(R_h)
    r2 = float(R_n)
    if r1 <= 0.0 or r2 <= 0.0:
        raise ValueError(f"Disc radii must be positive, got R_h={r1}, R_n={r2}")

    d = np.abs(np.asarray(R_b, dtype=np.float64))
    area_h = math.pi * r1 * r1
    out = np.zeros(d.shape, dtype=np.float64)

    contained = d <= abs(r1 - r2)
    out = np.where(contained, (math.pi * min(r1, r2) ** 2) / area_h, out)

    partial = (d > abs(r1 - r2)) & (d < (r1 + r2))
    if np.any(partial):
        dm = np.where(partial, d, 0.5 * (abs(r1 - r2) + (r1 + r2)))
        c1 = np.clip((dm * dm + r1 * r1 - r2 * r2) / np.maximum(2.0 * dm * r1, 1e-12), -1.0, 1.0)
        c2 = np.clip((dm * dm + r2 * r2 - r1 * r1) / np.maximum(2.0 * dm * r2, 1e-12), -1.0, 1.0)
        rad = np.maximum(
            (-dm + r1 + r2) * (dm + r1 - r2) * (dm - r1 + r2) * (dm + r1 + r2),
            0.0,
        )
        a_lens = r1 * r1 * np.arccos(c1) + r2 * r2 * np.arccos(c2) - 0.5 * np.sqrt(rad)
        out = np.where(partial, a_lens / area_h, out)

    return np.asarray(np.clip(out, 0.0, 1.0), dtype=np.float64)


@timed
def nfw_in_disc_overlap_fraction(
    R_b: FloatArray | float,
    r_s: float,
    r_trunc: float,
    R_n: float,
    *,
    r_ap_host: float | None = None,
    f_bcg: float = 0.0,
    n_quad: int = 24,
) -> FloatArray:
    """Projected 3D-truncated NFW-in-disc overlap fraction for host members lambda_1h.

    Integrates the exact circle-arc overlap fraction against the projected
    3D-truncated NFW radial satellite distribution inside ``min(r_trunc, r_ap_host)``
    plus an optional central BCG fraction ``f_bcg``.

    Args:
        R_b: Transverse separation(s) between host and neighbor centers.
        r_s: Satellite NFW scale radius in physical h^-1 Mpc (> 0).
        r_trunc: 3D halo truncation radius (e.g., R_200m) in physical h^-1 Mpc (> 0).
        R_n: Neighbor aperture radius in physical h^-1 Mpc (> 0).
        r_ap_host: Optional host aperture radius capping the host member radial domain.
            Defaults to ``r_trunc``.
        f_bcg: Central BCG weight fraction in ``[0, 1]`` (default ``0.0``).
        n_quad: Gauss-Legendre quadrature order for both projected radius and LOS depth.

    Returns:
        Host member overlap fraction ``f_ov^NFW(R_b)`` in ``[0, 1]`` matching ``R_b`` shape.

    Raises:
        ValueError: If radii are non-positive or ``f_bcg`` lies outside ``[0, 1]``.
    """
    if r_s <= 0.0 or r_trunc <= 0.0 or R_n <= 0.0:
        raise ValueError(f"r_s ({r_s}), r_trunc ({r_trunc}), and R_n ({R_n}) must be positive")
    if not (0.0 <= f_bcg <= 1.0):
        raise ValueError(f"f_bcg ({f_bcg}) must lie in [0, 1]")

    rb_a = np.abs(np.asarray(R_b, dtype=np.float64))
    scalar_in = rb_a.ndim == 0
    rb_1d = np.atleast_1d(rb_a).ravel()

    s_max = float(r_trunc) if r_ap_host is None else min(float(r_trunc), float(r_ap_host))
    gl_u, gl_w = np.polynomial.legendre.leggauss(n_quad)
    u01 = 0.5 * (gl_u + 1.0)
    w01 = 0.5 * gl_w

    s_nodes = np.maximum(s_max * u01, 1e-6 * s_max)
    # Exact projected 3D-truncated NFW surface density Sigma(s) via Gauss-Legendre LOS integral.
    l_max = np.sqrt(np.maximum(r_trunc * r_trunc - s_nodes * s_nodes, 0.0))
    l_mat = l_max[:, None] * u01[None, :]
    r_3d = np.sqrt(s_nodes[:, None] ** 2 + l_mat * l_mat)
    x_3d = np.maximum(r_3d / float(r_s), 1e-6)
    rho_3d = 1.0 / (x_3d * (1.0 + x_3d) ** 2)
    sigma_s = 2.0 * l_max * (rho_3d @ w01)

    w_s = (2.0 * math.pi * s_nodes * sigma_s) * (s_max * w01)
    w_s /= max(float(np.sum(w_s)), 1e-30)

    arc_mat = _circle_arc_overlap_fraction(s_nodes[None, :], rb_1d[:, None], float(R_n))
    f_sat = arc_mat @ w_s
    f_cen = (rb_1d <= float(R_n)).astype(np.float64)
    out = np.clip(float(f_bcg) * f_cen + (1.0 - float(f_bcg)) * f_sat, 0.0, 1.0)
    if scalar_in:
        return np.asarray(out[0], dtype=np.float64)
    return np.asarray(out.reshape(rb_a.shape), dtype=np.float64)


def _build_color_quadrature(
    chisq_max: float,
    n_color_df: int,
    n_quad_1d: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Build redshift-invariant 2D Gauss-Hermite x Gauss-Laguerre color quadrature."""
    hx, hw = np.polynomial.hermite.hermgauss(n_quad_1d)
    ep_1d = math.sqrt(2.0) * hx
    wp_1d = hw / math.sqrt(math.pi)

    alpha_lag = 0.5 * float(n_color_df - 1) - 1.0
    lx, lw = special.roots_genlaguerre(n_quad_1d, alpha_lag)
    et2_1d = 2.0 * np.asarray(lx, dtype=np.float64)
    wt_1d = np.asarray(lw, dtype=np.float64) / math.gamma(0.5 * float(n_color_df - 1))

    ep = np.broadcast_to(ep_1d[:, None], (n_quad_1d, n_quad_1d)).ravel()
    et2 = np.broadcast_to(et2_1d[None, :], (n_quad_1d, n_quad_1d)).ravel()
    w_col = (wp_1d[:, None] * wt_1d[None, :]).ravel()

    chi2_h = ep * ep + et2
    ok_h = chi2_h <= float(chisq_max)
    w_h = w_col * ok_h
    w_h_norm = w_h / max(float(np.sum(w_h)), 1e-30)
    rc_h = np.asarray(stats.chi2.pdf(np.maximum(chi2_h, 1e-5), df=n_color_df), dtype=np.float64)
    return ep, et2, chi2_h, w_h_norm, rc_h


def _eval_b_eff(
    b_eff_of_chi2: float | Callable[[FloatArray], FloatArray],
    chi2_arr: FloatArray,
) -> FloatArray:
    """Evaluate effective luminosity-normalized background b_eff(chi^2)."""
    if callable(b_eff_of_chi2):
        b_vals = np.asarray(b_eff_of_chi2(chi2_arr), dtype=np.float64)
    else:
        b_vals = np.full(chi2_arr.shape, float(b_eff_of_chi2), dtype=np.float64)
    return np.maximum(b_vals, 1e-12)


@timed
def color_overlap_attenuation(
    delta_s: FloatArray | float,
    *,
    lambda_host: float,
    lambda_neighbor: float,
    u_host: float,
    u_neighbor: float,
    b_eff_of_chi2: float | Callable[[FloatArray], FloatArray],
    mode: Literal["percolation", "pass2", "none"] = "percolation",
    chisq_max: float = 20.0,
    n_color_df: int = 3,
    n_quad_1d: int = 8,
) -> FloatArray:
    """Redshift-invariant shared color-error attenuation g_col(Delta s).

    Evaluates the shared color-error integral with host color distance
    ``chi_h^2 = eps_par^2 + eps_perp^2`` and neighbor color distance
    ``chi_b^2 = (eps_par - Delta s)^2 + eps_perp^2`` in Fisher color-stretch units.

    Args:
        delta_s: Color-stretch separation(s) ``Delta s = s(z_b) - s(z_h)``.
        lambda_host: Host cluster richness ``lambda_h``.
        lambda_neighbor: Neighbor cluster richness ``lambda_b``.
        u_host: Host radial filter amplitude ``u_r(lambda_h)``.
        u_neighbor: Neighbor radial filter amplitude ``u_r(lambda_b)``.
        b_eff_of_chi2: Effective background density ``b(m_eff, chi^2, z) / phi_RM(m_eff, z)``
            as a positive float or callable of ``chi^2``.
        mode: Resolution mode: ``"percolation"`` (multiplicative ``1 - p_mem,b``),
            ``"pass2"`` (competing-template fractional loss), or ``"none"`` (zeros).
        chisq_max: Hard color chi-squared cut.
        n_color_df: Color-space degrees of freedom (default 3).
        n_quad_1d: Quadrature order per dimension for ``(eps_par, eps_perp^2)``.

    Returns:
        Color-overlap attenuation ``g_col(Delta s)`` in ``[0, 1]`` matching ``delta_s`` shape.
    """
    ds_a = np.asarray(delta_s, dtype=np.float64)
    if mode == "none":
        return np.zeros(ds_a.shape, dtype=np.float64)

    scalar_in = ds_a.ndim == 0
    ds_1d = np.atleast_1d(ds_a).ravel()
    ep, et2, chi2_h, w_h_norm, rc_h = _build_color_quadrature(chisq_max, n_color_df, n_quad_1d)
    b_vec = _eval_b_eff(b_eff_of_chi2, chi2_h)

    chi2_b = (ep[None, :] - ds_1d[:, None]) ** 2 + et2[None, :]
    rc_b = np.where(
        chi2_b <= float(chisq_max),
        stats.chi2.pdf(np.maximum(chi2_b, 1e-5), df=n_color_df),
        0.0,
    )
    lu_b = (float(lambda_neighbor) * float(u_neighbor)) * rc_b

    if mode == "percolation":
        g_col = np.sum(w_h_norm[None, :] * (lu_b / np.maximum(lu_b + b_vec[None, :], 1e-30)), axis=1)
        out = np.clip(g_col, 0.0, 1.0)
    elif mode == "pass2":
        lu_h = (float(lambda_host) * float(u_host)) * rc_h
        p_iso = float(np.sum(w_h_norm * (lu_h / np.maximum(lu_h + b_vec, 1e-30))))
        p_deb = np.sum(
            w_h_norm[None, :] * (lu_h[None, :] / np.maximum(lu_h[None, :] + lu_b + b_vec[None, :], 1e-30)),
            axis=1,
        )
        out = np.clip((p_iso - p_deb) / max(p_iso, 1e-12), 0.0, 0.98)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    if scalar_in:
        return np.asarray(out[0], dtype=np.float64)
    return np.asarray(out.reshape(ds_a.shape), dtype=np.float64)


def _compound_poisson_fft(
    loss_3d: FloatArray,
    wt_3d: FloatArray,
    n_fft: int,
    dL: float,
) -> tuple[FloatArray, float]:
    """Compound-Poisson 1D FFT inversion of discrete single-encounter log-losses."""
    nu_hist = np.zeros(n_fft, dtype=np.float64)
    lv = loss_3d.ravel()
    wt = wt_3d.ravel()
    pos = (lv > 0.5 * dL) & (wt > 0.0)
    if np.any(pos):
        idx = np.clip(np.rint(lv[pos] / dL).astype(np.int64), 1, n_fft - 1)
        np.add.at(nu_hist, idx, wt[pos])
    rate = float(np.sum(nu_hist))
    if rate < 1e-8:
        pmf_zero: FloatArray = np.zeros(n_fft, dtype=np.float64)
        pmf_zero[0] = 1.0
        return pmf_zero, 0.0
    cf = np.fft.rfft(nu_hist)
    pmf: FloatArray = np.asarray(
        np.maximum(np.fft.irfft(np.exp(cf - rate), n=n_fft), 0.0),
        dtype=np.float64,
    )
    pmf /= max(float(np.sum(pmf)), 1e-12)
    return pmf, rate


def _abundance_match_clenspy(
    z: float,
    phi_obs_dndlnlam_dV: Callable[[FloatArray], FloatArray],
    cosmology_bundle: CosmologyBundle,
) -> tuple[Callable[[FloatArray], FloatArray], Callable[[FloatArray], FloatArray]]:
    """Blindly abundance-match observed candidate abundance phi_ob(lambda, z) to CLensPy HMF."""
    h_val = cosmology_bundle.h
    hmf = TinkerMassFunction(cosmo=cosmology_bundle.cosmo)

    lm_grid = np.linspace(12.2, 15.6, 260, dtype=np.float64)
    m_msun = (10.0**lm_grid) / h_val
    dlnm = math.log(10.0) * float(lm_grid[1] - lm_grid[0])
    dndlnm_h3 = np.asarray(hmf.dndlnm(m_msun, z=z), dtype=np.float64) / (h_val**3)
    ncum_hmf = np.cumsum((dndlnm_h3 * dlnm)[::-1])[::-1]

    lam_edges = np.geomspace(3.0, 300.0, 81, dtype=np.float64)
    lam_mids = np.sqrt(lam_edges[:-1] * lam_edges[1:])
    dlnlam = np.diff(np.log(lam_edges))
    phi_vals = np.maximum(np.asarray(phi_obs_dndlnlam_dV(lam_mids), dtype=np.float64), 1e-16)
    ncum_obs = np.cumsum((phi_vals * dlnlam)[::-1])[::-1]

    ln_edges_lo = np.log(lam_edges[:-1])
    log_nc_obs = np.log(np.maximum(ncum_obs, 1e-16))
    log_nc_hmf_rev = np.log(np.maximum(ncum_hmf[::-1], 1e-16))
    lm_rev = lm_grid[::-1]

    def _log10m_of_lam(lam_arr: FloatArray) -> FloatArray:
        lnc = np.interp(np.log(np.maximum(lam_arr, 3.0)), ln_edges_lo, log_nc_obs)
        return np.asarray(np.interp(lnc, log_nc_hmf_rev, lm_rev), dtype=np.float64)

    def _bias_of_lam(lam_arr: FloatArray) -> FloatArray:
        m_hi = 10.0 ** _log10m_of_lam(lam_arr)
        return np.atleast_1d(np.asarray(cosmology_bundle.halo_bias_tinker10(m_hi, z), dtype=np.float64))

    return _log10m_of_lam, _bias_of_lam


def _r200m_phys_hiMpc(m_hiMsun: FloatArray, z: float, omega_m0: float) -> FloatArray:
    """Physical R_200m in h^-1 Mpc for halo mass in h^-1 Msun."""
    rho_m0 = float(omega_m0) * _RHO_C0_H2
    r_com = np.power(3.0 * np.maximum(m_hiMsun, 1e11) / (4.0 * math.pi * 200.0 * rho_m0), 1.0 / 3.0)
    return np.asarray(r_com / (1.0 + float(z)), dtype=np.float64)


@timed
def compute_neighbor_overlap_loss_distribution(
    *,
    z: float,
    lambda_host_grid: FloatArray,
    phi_obs_dndlnlam_dV: Callable[[FloatArray], FloatArray],
    color_coord: ColorStretchCoordinate,
    config: NeighborOverlapConfig | None = None,
    b_eff_of_chi2: float | Callable[[FloatArray], FloatArray] = 0.35,
    r_s_sat_of_lambda: Callable[[float], float] | None = None,
    r_trunc_of_lambda: Callable[[float], float] | None = None,
    f_1h_of_lambda: Callable[[float], float] | None = None,
    exppl_params: ExpPLClusteringParams | None = None,
    cosmology_bundle: CosmologyBundle | None = None,
    dchi_dz_hiMpc: float | None = None,
    lambda_neighbor_edges: FloatArray | None = None,
) -> NeighborOverlapResult:
    """Compute 1-halo log-loss mixture P_ov(L) and 2-halo cross-retention Q_2h.

    Driven strictly by blind observed candidate abundance ``phi_obs_dndlnlam_dV``,
    the standalone Fisher color-stretch coordinate ``color_coord`` with volume
    element ``d chi = (d chi / dz) * sigma_c(z) * d(Delta s)``, and 1D FFT
    Compound-Poisson compounding over ``k = 0, 1, 2, ...`` neighbors.

    Args:
        z: Redshift at which to evaluate the overlap operator.
        lambda_host_grid: 1D array of host richness values ``lambda_h``.
        phi_obs_dndlnlam_dV: Blind observed candidate abundance ``dn_ob / d ln lambda_b``
            in ``(h^-1 Mpc)^-3``.
        color_coord: Standalone Fisher ``ColorStretchCoordinate`` giving ``sigma_c(z)``.
        config: Validated ``NeighborOverlapConfig`` (defaults to percolation + ExpPL).
        b_eff_of_chi2: Effective background density ``b / phi_RM`` as a float or callable
            of ``chi^2``.
        r_s_sat_of_lambda: Optional blind satellite scale radius ``r_s,sat(lambda_h)``
            in physical h^-1 Mpc.
        r_trunc_of_lambda: Optional host truncation radius ``r_trunc(lambda_h)`` in
            physical h^-1 Mpc.
        f_1h_of_lambda: Optional blind host member fraction ``f_1h(lambda_h)`` used for
            1D fixed-point Pass-2 aperture shrinkage feedback.
        exppl_params: Blind ``ExpPLClusteringParams`` used when
            ``clustering_mode == "cosmology_free_exppl"``.
        cosmology_bundle: ``CosmologyBundle`` wrapping CLensPy (required when
            ``clustering_mode == "cosmology_dependent"``; ignored in
            ``"cosmology_free_exppl"`` mode so ``P(k)``, ``S_8``, HMF, and halo bias
            never enter).
        dchi_dz_hiMpc: Optional comoving radial derivative ``d chi / dz`` in h^-1 Mpc.
            In ``"cosmology_free_exppl"`` mode, omitting ``dchi_dz_hiMpc`` falls back
            to a fixed flat ``Omega_m0 = 0.30`` geometric distance conversion; passing
            ``dchi_dz_hiMpc`` explicitly removes even that geometric distance default.
        lambda_neighbor_edges: Optional strictly increasing neighbor richness bin edges.

    Returns:
        ``NeighborOverlapResult`` containing ``pmf_1h``, ``pmf_2h_cross``, ``Q_2h_mean``,
        expected neighbor counts, BCG completeness, and Pass-2 self-deblending curve.

    Raises:
        ValueError: If ``cosmology_dependent`` mode is selected without ``cosmology_bundle``
            or if grids are invalid.
    """
    cfg = NeighborOverlapConfig() if config is None else config
    lam_h_grid = np.asarray(lambda_host_grid, dtype=np.float64)
    if lam_h_grid.ndim != 1 or lam_h_grid.size < 1 or np.any(lam_h_grid <= 0.0):
        raise ValueError("lambda_host_grid must be a 1D array of positive host richness values")

    if lambda_neighbor_edges is None:
        lam_b_edges = np.geomspace(cfg.lambda_min_neighbor, 180.0, 10, dtype=np.float64)
    else:
        lam_b_edges = np.asarray(lambda_neighbor_edges, dtype=np.float64)
        if lam_b_edges.ndim != 1 or lam_b_edges.size < 2 or np.any(np.diff(lam_b_edges) <= 0.0):
            raise ValueError("lambda_neighbor_edges must be strictly increasing with >= 2 values")
    lam_b_arr = np.sqrt(lam_b_edges[:-1] * lam_b_edges[1:])
    dlnlb_arr = np.diff(np.log(lam_b_edges))

    n_lh = lam_h_grid.size
    n_lb = lam_b_arr.size
    L_grid = np.arange(cfg.n_fft, dtype=np.float64) * cfg.dL

    # Fast isolated baseline path when mode == "none".
    if cfg.mode == "none":
        pmf_delta = np.zeros((n_lh, cfg.n_fft), dtype=np.float64)
        pmf_delta[:, 0] = 1.0
        return NeighborOverlapResult(
            mode=cfg.mode,
            clustering_mode=cfg.clustering_mode,
            z=float(z),
            lambda_host_grid=lam_h_grid,
            lambda_neighbor_grid=lam_b_arr,
            L_grid=L_grid,
            pmf_1h=pmf_delta.copy(),
            pmf_2h_cross=pmf_delta.copy(),
            Q_2h_mean=np.ones(n_lh, dtype=np.float64),
            mean_loss_1h=np.zeros(n_lh, dtype=np.float64),
            expected_neighbors_1h=np.zeros(n_lh, dtype=np.float64),
            expected_neighbors_2h=np.zeros(n_lh, dtype=np.float64),
            bcg_mask_completeness=np.ones(n_lh, dtype=np.float64),
            r_self_pass2=np.ones((n_lh, n_lb), dtype=np.float64),
        )

    if cfg.clustering_mode == "cosmology_dependent" and cosmology_bundle is None:
        raise ValueError("cosmology_bundle is required when clustering_mode='cosmology_dependent'")

    # Volume element in (R_b, Delta s) via standalone Fisher sigma_c(z).
    sig_c_z = float(color_coord.sigma_c_of_z(float(z)))
    if dchi_dz_hiMpc is not None:
        dchi_dz_h = float(dchi_dz_hiMpc)
    elif cfg.clustering_mode == "cosmology_dependent" and cosmology_bundle is not None:
        dchi_dz_h = cosmology_bundle.dchi_dz_hiMpc(float(z))
    else:
        ez_fid = math.sqrt(_FIDUCIAL_OM0_GEOM * (1.0 + float(z)) ** 3 + (1.0 - _FIDUCIAL_OM0_GEOM))
        dchi_dz_h = (_C_KM_S / 100.0) / ez_fid

    r_edges = np.linspace(0.0, 1.75, cfg.n_rb_bins + 1, dtype=np.float64)
    r_b_arr = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr_arr = np.diff(r_edges)

    ds_edges = np.linspace(0.0, cfg.max_delta_s, cfg.n_ds_bins + 1, dtype=np.float64)
    ds_arr = 0.5 * (ds_edges[:-1] + ds_edges[1:])
    dds_arr = np.diff(ds_edges)

    pi_com_h = ds_arr * sig_c_z * dchi_dz_h
    dpi_com_h = dds_arr * sig_c_z * dchi_dz_h
    r_com_h = (1.0 + float(z)) * r_b_arr
    dr_com_h = (1.0 + float(z)) * dr_arr
    # Factor of 2 accounts for symmetric +/- Delta s sides along the line of sight.
    dv_2d = 2.0 * (2.0 * math.pi * r_com_h * dr_com_h)[:, None] * dpi_com_h[None, :]
    r_com_3d_h = np.sqrt(r_com_h[:, None] ** 2 + pi_com_h[None, :] ** 2)
    r_phys_3d_h = r_com_3d_h / (1.0 + float(z))

    phi_b_dln = np.maximum(np.asarray(phi_obs_dndlnlam_dV(lam_b_arr), dtype=np.float64), 0.0) * dlnlb_arr
    rlam_b_arr = _r_lam_phys_hiMpc(lam_b_arr)
    u_nfw_b = np.array([_u_bar_nfw(float(lb)) for lb in lam_b_arr], dtype=np.float64)
    u_disc_b = np.array([_u_bar_disc(float(lb)) for lb in lam_b_arr], dtype=np.float64)

    # Clustering backend setup (strictly separated to preserve zero cosmology drift in ExpPL mode).
    exppl = ExpPLClusteringParams() if exppl_params is None else exppl_params
    lm_am_fn: Callable[[FloatArray], FloatArray] | None = None
    b_am_fn: Callable[[FloatArray], FloatArray] | None = None
    xi_nl_2d: FloatArray | None = None
    r200_b_am: FloatArray | None = None
    b_b_am: FloatArray | None = None

    if cfg.clustering_mode == "cosmology_dependent":
        assert cosmology_bundle is not None
        lm_am_fn, b_am_fn = _abundance_match_clenspy(float(z), phi_obs_dndlnlam_dV, cosmology_bundle)
        pk_nl = cosmology_bundle.pk_nl
        two_halo = TwoHaloTerm(pk_nl.k, pk_nl(pk_nl.k, z=float(z)), zvec=float(z))
        r_com_mpc_2d = r_com_3d_h / cosmology_bundle.h
        xi_nl_2d = np.asarray(
            two_halo.xi(np.clip(r_com_mpc_2d.ravel(), 0.2, 400.0), float(z)),
            dtype=np.float64,
        ).reshape(r_com_mpc_2d.shape)
        m_b_am = 10.0 ** lm_am_fn(lam_b_arr)
        b_b_am = b_am_fn(lam_b_arr)
        r200_b_am = _r200m_phys_hiMpc(m_b_am, float(z), cosmology_bundle.config.Omega_m0)
        xi_exppl_2d = np.zeros_like(r_com_3d_h)
        b_rel_b = np.ones(n_lb, dtype=np.float64)
    else:
        xi_exppl_2d = (
            exppl.amplitude
            * np.power(np.maximum(r_com_3d_h, 0.2) / exppl.r_piv_hiMpc, -exppl.gamma)
            * np.exp(-r_com_3d_h / exppl.r_cut_hiMpc)
        )
        b_rel_b = exppl.bias_norm_at_pivot * np.power(lam_b_arr / exppl.bias_lambda_pivot, exppl.bias_slope)

    # Precompute redshift-invariant color quadrature once across all (lambda_h, lambda_b).
    ep, et2, chi2_h, w_h_norm, rc_h = _build_color_quadrature(
        cfg.chisq_max, cfg.n_color_df, cfg.n_color_quad_1d
    )
    b_vec = _eval_b_eff(b_eff_of_chi2, chi2_h)
    chi2_b_ds = (ep[None, :] - ds_arr[:, None]) ** 2 + et2[None, :]
    rc_b_ds = np.where(
        chi2_b_ds <= cfg.chisq_max,
        stats.chi2.pdf(np.maximum(chi2_b_ds, 1e-5), df=cfg.n_color_df),
        0.0,
    )

    pmf_1h = np.zeros((n_lh, cfg.n_fft), dtype=np.float64)
    pmf_2h_cross = np.zeros((n_lh, cfg.n_fft), dtype=np.float64)
    q_2h_mean = np.ones(n_lh, dtype=np.float64)
    mean_loss_1h = np.zeros(n_lh, dtype=np.float64)
    exp_nbr_1h = np.zeros(n_lh, dtype=np.float64)
    exp_nbr_2h = np.zeros(n_lh, dtype=np.float64)
    bcg_comp = np.ones(n_lh, dtype=np.float64)
    r_self_pass2 = np.ones((n_lh, n_lb), dtype=np.float64)
    exp_neg_L = np.exp(-L_grid)

    for il, lh_val in enumerate(lam_h_grid):
        lh = float(lh_val)
        rlam_h = float(_r_lam_phys_hiMpc(lh))
        f_bcg = 1.0 / max(lh / 0.80, 5.0)
        f1h_val = 0.78 if f_1h_of_lambda is None else float(np.clip(f_1h_of_lambda(lh), 0.30, 0.98))
        uh_nfw = _u_bar_nfw(lh)
        uh_disc = _u_bar_disc(lh)

        # Host satellite scale radius & truncation radius (blind default or CLensPy AM).
        if cfg.clustering_mode == "cosmology_dependent":
            assert cosmology_bundle is not None and lm_am_fn is not None and b_am_fn is not None
            assert xi_nl_2d is not None and b_b_am is not None and r200_b_am is not None
            m_h_am = float(10.0 ** lm_am_fn(np.array([lh]))[0])
            b_h_am = float(b_am_fn(np.array([lh]))[0])
            r200_h_am = float(_r200m_phys_hiMpc(np.array([m_h_am]), float(z), cosmology_bundle.config.Omega_m0)[0])
            c_sat_h = 1.4 * float(duffy08(m_h_am, float(z), mass_def="200m"))
            r_trunc_h = r200_h_am if r_trunc_of_lambda is None else float(r_trunc_of_lambda(lh))
            r_s_h = (r_trunc_h / max(c_sat_h, 0.5)) if r_s_sat_of_lambda is None else float(r_s_sat_of_lambda(lh))
        else:
            r_trunc_h = (1.15 * rlam_h) if r_trunc_of_lambda is None else float(r_trunc_of_lambda(lh))
            r_s_h = (0.25 * rlam_h) if r_s_sat_of_lambda is None else float(r_s_sat_of_lambda(lh))
            b_h_am = 0.0
            r200_h_am = 0.0

        # Encounter rate weights wt(ilb, irb, ids).
        wt_all = np.zeros((n_lb, r_b_arr.size, ds_arr.size), dtype=np.float64)
        b_rel_h = exppl.bias_norm_at_pivot * ((lh / exppl.bias_lambda_pivot) ** exppl.bias_slope)
        for ilb in range(n_lb):
            if cfg.clustering_mode == "cosmology_dependent":
                assert xi_nl_2d is not None and b_b_am is not None and r200_b_am is not None
                r_ex = cfg.r_excl_factor * (r200_h_am + float(r200_b_am[ilb]))
                wt_all[ilb] = (
                    phi_b_dln[ilb]
                    * dv_2d
                    * (1.0 + b_h_am * float(b_b_am[ilb]) * xi_nl_2d)
                    * (r_phys_3d_h >= r_ex)
                )
            else:
                r_ex = exppl.r_excl_ap_factor * (rlam_h + float(rlam_b_arr[ilb]))
                wt_all[ilb] = (
                    phi_b_dln[ilb]
                    * dv_2d
                    * (1.0 + b_rel_h * float(b_rel_b[ilb]) * xi_exppl_2d)
                    * (r_phys_3d_h >= r_ex)
                )

        if cfg.mode == "percolation":
            w_richer = np.clip((np.log(lam_b_edges[1:]) - math.log(lh)) / dlnlb_arr, 0.0, 1.0)
            wt_eff = wt_all * w_richer[:, None, None]
        else:
            wt_eff = wt_all

        loss_1h = np.zeros((n_lb, r_b_arr.size, ds_arr.size), dtype=np.float64)
        loss_2h = np.zeros((n_lb, r_b_arr.size, ds_arr.size), dtype=np.float64)
        p_bcg_drop = np.zeros((n_lb, r_b_arr.size, ds_arr.size), dtype=np.float64)

        lu_h_nfw = (lh * uh_nfw) * rc_h
        p_iso_nfw = float(np.sum(w_h_norm * (lu_h_nfw / np.maximum(lu_h_nfw + b_vec, 1e-30))))
        lu_h_disc = (lh * uh_disc) * rc_h
        p_iso_disc = float(np.sum(w_h_norm * (lu_h_disc / np.maximum(lu_h_disc + b_vec, 1e-30))))

        for ilb, lb_val in enumerate(lam_b_arr):
            lb = float(lb_val)
            rlb = float(rlam_b_arr[ilb])

            f_nfw = nfw_in_disc_overlap_fraction(
                r_b_arr, r_s_h, r_trunc_h, rlb, r_ap_host=rlam_h, f_bcg=f_bcg
            )
            p_2d = two_disc_overlap_fraction(r_b_arr, rlam_h, rlb)

            lu_b_nfw = (lb * float(u_nfw_b[ilb])) * rc_b_ds
            lu_b_disc = (lb * float(u_disc_b[ilb])) * rc_b_ds

            if cfg.mode == "percolation":
                g_col_1h = np.sum(
                    w_h_norm[None, :] * (lu_b_nfw / np.maximum(lu_b_nfw + b_vec[None, :], 1e-30)),
                    axis=1,
                )
                g_col_2h = np.sum(
                    w_h_norm[None, :] * (lu_b_disc / np.maximum(lu_b_disc + b_vec[None, :], 1e-30)),
                    axis=1,
                )
                d1h = np.clip(f_nfw[:, None] * g_col_1h[None, :], 0.0, 0.92)
                d2h = np.clip(p_2d[:, None] * g_col_2h[None, :], 0.0, 0.92)

                rmask_b = cfg.r_mask_norm_phys_hiMpc * ((lb / 100.0) ** cfg.r_mask_slope)
                p_bcg_drop[ilb] = (r_b_arr <= rmask_b)[:, None] * g_col_1h[None, :]
            else:
                p_deb_nfw = np.sum(
                    w_h_norm[None, :]
                    * (lu_h_nfw[None, :] / np.maximum(lu_h_nfw[None, :] + lu_b_nfw + b_vec[None, :], 1e-30)),
                    axis=1,
                )
                g_col_1h = np.clip((p_iso_nfw - p_deb_nfw) / max(p_iso_nfw, 1e-12), 0.0, 0.98)

                p_deb_disc = np.sum(
                    w_h_norm[None, :]
                    * (
                        lu_h_disc[None, :]
                        / np.maximum(lu_h_disc[None, :] + lu_b_disc + b_vec[None, :], 1e-30)
                    ),
                    axis=1,
                )
                g_col_2h = np.clip((p_iso_disc - p_deb_disc) / max(p_iso_disc, 1e-12), 0.0, 0.98)

                d1h = np.clip(f_nfw[:, None] * g_col_1h[None, :], 0.0, 0.92)
                if cfg.use_aperture_shrinkage_feedback:
                    f_cur = np.ones_like(d1h)
                    d_eff = d1h
                    for _ in range(3):
                        boost_c = 1.0 / np.maximum(np.power(f_cur, 0.55), 0.35)
                        d_eff = np.clip(d1h * boost_c / (1.0 + d1h * (boost_c - 1.0)), 0.0, 0.93)
                        f_cur = np.clip(1.0 - f1h_val * d_eff, 0.25, 1.0)
                    d1h = d_eff

                d2h = np.clip(p_2d[:, None] * g_col_2h[None, :], 0.0, 0.92)

                # First-principles companion self-deblending retention r_self(lambda_h, lambda_b).
                lu_b_self = (lb * float(u_nfw_b[ilb])) * rc_h
                lu_h_on_b = (lh * uh_disc) * rc_b_ds
                p_h_raw = np.sum(
                    w_h_norm[None, :] * (lu_h_on_b / np.maximum(lu_h_on_b + b_vec[None, :], 1e-30)),
                    axis=1,
                )
                p_h_deb = np.sum(
                    w_h_norm[None, :]
                    * (
                        lu_h_on_b
                        / np.maximum(lu_h_on_b + lu_b_self[None, :] + b_vec[None, :], 1e-30)
                    ),
                    axis=1,
                )
                r_self_pass2[il, ilb] = float(
                    np.sum(p_h_deb * dds_arr) / max(float(np.sum(p_h_raw * dds_arr)), 1e-12)
                )

            lv_1h = -np.log(np.maximum(1.0 - d1h, 0.05))
            loss_1h[ilb] = np.where(lv_1h >= cfg.loss_threshold, lv_1h, 0.0)
            loss_2h[ilb] = -np.log(np.maximum(1.0 - d2h, 0.05))

        if cfg.mode == "percolation":
            rate_bcg = float(np.sum(wt_eff * p_bcg_drop))
            bcg_comp[il] = math.exp(-max(rate_bcg, 0.0))
            wt_unmasked = wt_eff * (1.0 - p_bcg_drop)
        else:
            wt_unmasked = wt_eff

        pmf_1h[il], exp_nbr_1h[il] = _compound_poisson_fft(loss_1h, wt_unmasked, cfg.n_fft, cfg.dL)
        pmf_2h_cross[il], exp_nbr_2h[il] = _compound_poisson_fft(loss_2h, wt_unmasked, cfg.n_fft, cfg.dL)
        mean_loss_1h[il] = float(np.sum(pmf_1h[il] * L_grid))
        q_2h_mean[il] = float(np.sum(pmf_2h_cross[il] * exp_neg_L))

    return NeighborOverlapResult(
        mode=cfg.mode,
        clustering_mode=cfg.clustering_mode,
        z=float(z),
        lambda_host_grid=lam_h_grid,
        lambda_neighbor_grid=lam_b_arr,
        L_grid=L_grid,
        pmf_1h=pmf_1h,
        pmf_2h_cross=pmf_2h_cross,
        Q_2h_mean=q_2h_mean,
        mean_loss_1h=mean_loss_1h,
        expected_neighbors_1h=exp_nbr_1h,
        expected_neighbors_2h=exp_nbr_2h,
        bcg_mask_completeness=bcg_comp,
        r_self_pass2=r_self_pass2,
    )
