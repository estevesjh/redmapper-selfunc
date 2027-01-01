"""Strictly blind 3D host richness recovery A_lambda and conditional exceedance probability.

Implements Layer 3 host-halo member recovery ``A_lambda = lambda_1h / lambda_tr``
and the conditional exceedance probability ``P(lambda_1h >= Delta | lambda_tr, z; lambda_cut)``
strictly from blind optical survey photometry, inner 1-halo clustering scales,
color-stretch photometric-redshift quadrature, optical mis-centering, discrete
Analytic Delta s neighbor-overlap losses, binomial plus coherent scatter, and
blind sky-mask attenuation.

No simulation halo mass or truth membership labels are required. An optional
cosmology-dependent helper maps halo mass ``M_200m`` onto ``r_{s,sat}`` via
``CLensPy`` when comparing against halo-model expectations in a fiducial
cosmology.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from clenspy.cosmology.concentration import duffy08
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import special, stats

from redmapper_selfunc.cosmology.background import (
    CosmologyBundle,
    cosmology_bundle_from_astropy,
    get_cosmology_bundle,
)
from redmapper_selfunc.selection.neighbor_overlap import NeighborOverlapResult
from redmapper_selfunc.selection.single_galaxy_jump_kernel import (
    RedmapperBackgroundLike,
    RedmapperConfigLike,
    RedSequenceParLike,
    redmapper_color_chisq_density,
    redmapper_luminosity_taper,
    redmapper_nfw_radial_filter,
    redmapper_radial_taper,
    redmapper_schechter_luminosity_filter,
)
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
    photoz_quadrature_nodes,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_STRICT_CFG = ConfigDict(extra="forbid", validate_assignment=True)
_STRICT_ARBITRARY_CFG = ConfigDict(
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)
_SQRT2 = math.sqrt(2.0)


@functools.lru_cache(maxsize=16)
def _gl_01(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Cached Gauss-Legendre nodes and weights mapped onto ``[0, 1]``."""
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)
    return (
        np.asarray(0.5 * (x_gl + 1.0), dtype=np.float64),
        np.asarray(0.5 * w_gl, dtype=np.float64),
    )


@functools.lru_cache(maxsize=16)
def _gh_std_normal(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Cached standard-normal Gauss-Hermite nodes ``z_q`` and weights ``p_q``."""
    x_gh, w_gh = np.polynomial.hermite.hermgauss(n_nodes)
    return (
        np.asarray(_SQRT2 * x_gh, dtype=np.float64),
        np.asarray(w_gh / math.sqrt(math.pi), dtype=np.float64),
    )


@functools.lru_cache(maxsize=16)
def _color_space_quadrature(
    n_colors: int,
    n_quad_1d: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cached Gauss-Hermite x Gauss-Laguerre quadrature for ``(eps_par, eps_perp^2)``.

    Decomposes a standard ``N_col``-dimensional color residual vector into the
    component parallel to the redshift tangent vector ``eps_par ~ N(0, 1)`` and
    the orthogonal squared norm ``eps_perp^2 ~ chi^2(N_col - 1)``.
    """
    ep_1d, wp_1d = _gh_std_normal(n_quad_1d)
    if n_colors == 1:
        return ep_1d, np.zeros_like(ep_1d), wp_1d

    alpha_lag = 0.5 * float(n_colors - 1) - 1.0
    lx, lw = special.roots_genlaguerre(n_quad_1d, alpha_lag)
    et2_1d = 2.0 * np.asarray(lx, dtype=np.float64)
    wt_1d = np.asarray(lw, dtype=np.float64) / math.gamma(0.5 * float(n_colors - 1))

    ep = np.broadcast_to(ep_1d[:, None], (n_quad_1d, n_quad_1d)).ravel()
    et2 = np.broadcast_to(et2_1d[None, :], (n_quad_1d, n_quad_1d)).ravel()
    w_col_raw = np.asarray((wp_1d[:, None] * wt_1d[None, :]).ravel(), dtype=np.float64)
    w_col = w_col_raw / max(float(np.sum(w_col_raw)), 1e-30)
    return (
        np.asarray(ep, dtype=np.float64),
        np.asarray(et2, dtype=np.float64),
        np.asarray(w_col, dtype=np.float64),
    )


def _r_lambda_phys_hiMpc(lam: float) -> float:
    """Physical redMaPPer richness radius ``R_lambda = (lambda / 100)^0.2`` in h^-1 Mpc."""
    return float((max(float(lam), 1.0) / 100.0) ** 0.2)


# ---------------------------------------------------------------------------
# Strict Pydantic configuration models (extra="forbid")
# ---------------------------------------------------------------------------


class SatelliteProfileConfig(BaseModel):
    """Blind physical satellite radial profile configuration calibrated from inner ``xi_{c lambda}``.

    Parameterizes the physical satellite scale radius ``r_{s,sat}(lambda_tr, z)``
    and truncation radius ``r_trunc(lambda_tr)`` for either a 3D-truncated NFW or
    3D-truncated Einasto profile without requiring simulation halo masses.

    Attributes:
        profile_type: Radial profile family, ``"truncated_nfw"`` or ``"einasto"``.
        r_s_20_phys_hiMpc: Physical satellite scale radius at ``(lambda_pivot, z_pivot)``
            in h^-1 Mpc.
        r_s_slope: Power-law richness slope in ``(lambda_tr / lambda_pivot)``.
        r_s_z_slope: Redshift evolution exponent in ``(1 + z) / (1 + z_pivot)``.
        r_trunc_over_rlam: Ratio of 3D halo truncation radius to physical
            ``R_lambda(lambda_tr)``.
        r_trunc_phys_hiMpc: Optional explicit physical truncation radius in h^-1 Mpc
            overriding ``r_trunc_over_rlam``.
        einasto_alpha: Einasto shape parameter ``alpha_E`` (used when
            ``profile_type == "einasto"``).
        lambda_pivot: Pivot richness for the scale-radius scaling relation.
        z_pivot: Pivot redshift for the scale-radius scaling relation.
        include_central_bcg: If ``True``, include a central BCG fraction
            ``1 / max(lambda_tr, 1)`` (floored by ``f_bcg_floor`` and capped at ``0.5``).
        f_bcg_floor: Optional minimum central BCG weight fraction.
        r_s_min_phys_hiMpc: Lower physical scale-radius guard in h^-1 Mpc.
        r_s_max_phys_hiMpc: Upper physical scale-radius guard in h^-1 Mpc.
    """

    model_config = _STRICT_CFG

    profile_type: Literal["truncated_nfw", "einasto"] = "truncated_nfw"
    r_s_20_phys_hiMpc: float = Field(default=0.22, gt=0.0)
    r_s_slope: float = Field(default=0.22, ge=-0.5, le=1.0)
    r_s_z_slope: float = Field(default=-0.50, ge=-2.5, le=2.5)
    r_trunc_over_rlam: float = Field(default=1.15, gt=0.1, le=5.0)
    r_trunc_slope: float = Field(default=0.33, ge=-0.5, le=1.0)
    r_trunc_z_slope: float = Field(default=-1.0, ge=-2.5, le=1.0)
    r_trunc_phys_hiMpc: float | None = Field(default=None, gt=0.0)
    einasto_alpha: float = Field(default=0.20, gt=0.02, le=1.5)
    lambda_pivot: float = Field(default=20.0, gt=0.0)
    z_pivot: float = Field(default=0.40, ge=0.0)
    include_central_bcg: bool = True
    f_bcg_floor: float = Field(default=0.0, ge=0.0, le=0.5)
    r_s_min_phys_hiMpc: float = Field(default=0.03, gt=0.0)
    r_s_max_phys_hiMpc: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_radii(self) -> SatelliteProfileConfig:
        if self.r_s_max_phys_hiMpc <= self.r_s_min_phys_hiMpc:
            raise ValueError("r_s_max_phys_hiMpc must exceed r_s_min_phys_hiMpc")
        return self

    def scale_radius_phys_hiMpc(self, lambda_tr: float, z_eff: float) -> float:
        """Evaluate physical satellite scale radius ``r_{s,sat}(lambda_tr, z)`` in h^-1 Mpc."""
        lam_ratio = max(float(lambda_tr), 1.0) / self.lambda_pivot
        z_ratio = (1.0 + float(z_eff)) / (1.0 + self.z_pivot)
        val = self.r_s_20_phys_hiMpc * (lam_ratio**self.r_s_slope) * (z_ratio**self.r_s_z_slope)
        return float(np.clip(val, self.r_s_min_phys_hiMpc, self.r_s_max_phys_hiMpc))

    def truncation_radius_phys_hiMpc(self, lambda_tr: float, z_eff: float | None = None) -> float:
        """Evaluate 3D physical satellite truncation radius ``r_trunc(lambda_tr, z)`` in h^-1 Mpc.

        Defaults to physical ``R_200m`` scaling ``(lambda_tr / lambda_pivot)^r_trunc_slope``
        times ``((1 + z) / (1 + z_pivot))^r_trunc_z_slope`` normalized at
        ``r_trunc_over_rlam * R_lambda(lambda_pivot)`` so fixed physical ``R_lambda``
        naturally encloses a larger fraction of the halo at higher redshift.
        """
        if self.r_trunc_phys_hiMpc is not None:
            return float(self.r_trunc_phys_hiMpc)
        r_piv = self.r_trunc_over_rlam * _r_lambda_phys_hiMpc(self.lambda_pivot)
        lam_ratio = max(float(lambda_tr), 1.0) / self.lambda_pivot
        z_val = self.z_pivot if z_eff is None else float(z_eff)
        z_ratio = (1.0 + z_val) / (1.0 + self.z_pivot)
        return float(r_piv * (lam_ratio**self.r_trunc_slope) * (z_ratio**self.r_trunc_z_slope))

    def bcg_weight(self, lambda_tr: float) -> float:
        """Return central BCG member weight fraction in ``[0, 0.5]``."""
        if not self.include_central_bcg:
            return 0.0
        return float(min(max(1.0 / max(float(lambda_tr), 1.0), self.f_bcg_floor), 0.5))


class RedFractionConfig(BaseModel):
    """Blind radial red-sequence fraction ``f_red(R, z)`` configuration.

    Supports either a smooth parametric radial profile or an empirically
    measured radial profile tabulated from background-subtracted cluster color
    bands.

    Attributes:
        mode: Profile representation, ``"parametric"`` or ``"measured_table"``.
        f_red_center: Central red-sequence fraction at ``R = 0`` (parametric mode).
        f_red_outer: Outer asymptotic red-sequence fraction (parametric mode).
        r_trans_phys_hiMpc: Physical radial transition scale in h^-1 Mpc (parametric mode).
        z_slope: Linear redshift trend ``df_red / dz`` around ``z_pivot``.
        z_pivot: Pivot redshift for the linear redshift trend.
        r_grid_phys_hiMpc: Strictly increasing physical radius knots in h^-1 Mpc
            (required in ``"measured_table"`` mode).
        f_red_values: Measured red-sequence fractions in ``[0, 1]`` matching
            ``r_grid_phys_hiMpc`` (required in ``"measured_table"`` mode).
    """

    model_config = _STRICT_CFG

    mode: Literal["parametric", "measured_table"] = "parametric"
    f_red_center: float = Field(default=0.92, gt=0.0, le=1.0)
    f_red_outer: float = Field(default=0.72, gt=0.0, le=1.0)
    r_trans_phys_hiMpc: float = Field(default=0.65, gt=0.0)
    z_slope: float = Field(default=-0.10, ge=-1.0, le=1.0)
    z_pivot: float = Field(default=0.40, ge=0.0)
    r_grid_phys_hiMpc: list[float] | None = None
    f_red_values: list[float] | None = None

    @model_validator(mode="after")
    def _validate_red_fraction(self) -> RedFractionConfig:
        if self.mode == "measured_table":
            if self.r_grid_phys_hiMpc is None or self.f_red_values is None:
                raise ValueError(
                    "measured_table RedFractionConfig requires both r_grid_phys_hiMpc and f_red_values"
                )
            r_arr = np.asarray(self.r_grid_phys_hiMpc, dtype=np.float64)
            f_arr = np.asarray(self.f_red_values, dtype=np.float64)
            if r_arr.ndim != 1 or r_arr.size < 2 or r_arr.shape != f_arr.shape:
                raise ValueError("r_grid_phys_hiMpc and f_red_values must be 1D sequences of equal length >= 2")
            if np.any(np.diff(r_arr) <= 0.0) or np.any(r_arr < 0.0):
                raise ValueError("r_grid_phys_hiMpc must be non-negative and strictly increasing")
            if np.any(f_arr < 0.0) or np.any(f_arr > 1.0) or not np.all(np.isfinite(f_arr)):
                raise ValueError("f_red_values must lie within [0, 1]")
        return self

    def evaluate(self, R_phys_hiMpc: FloatArray | float, z_eff: float) -> FloatArray:
        """Evaluate the red-sequence fraction ``f_red(R, z)`` in ``[0, 1]``."""
        r_arr = np.maximum(np.asarray(R_phys_hiMpc, dtype=np.float64), 0.0)
        z_corr = self.z_slope * (float(z_eff) - self.z_pivot)
        if self.mode == "measured_table":
            assert self.r_grid_phys_hiMpc is not None and self.f_red_values is not None
            r_tab = np.asarray(self.r_grid_phys_hiMpc, dtype=np.float64)
            f_tab = np.asarray(self.f_red_values, dtype=np.float64)
            base = np.interp(r_arr, r_tab, f_tab, left=float(f_tab[0]), right=float(f_tab[-1]))
            return np.asarray(np.clip(base + z_corr, 0.0, 1.0), dtype=np.float64)

        base = self.f_red_outer + (self.f_red_center - self.f_red_outer) * np.exp(
            -r_arr / self.r_trans_phys_hiMpc
        )
        return np.asarray(np.clip(base + z_corr, 0.0, 1.0), dtype=np.float64)


class MiscenteringConfig(BaseModel):
    """Swappable optical mis-centering prior ``P(R_off | R_lambda)`` configuration.

    Supports three modes:
    - ``"external_gamma_prior"``: X-ray/SZ-calibrated Gamma mixture with
      mis-centered fraction ``f_mis`` and dimensionless offset scale
      ``tau_mis = sigma_off / R_lambda``.
    - ``"self_calibrated_core"``: Blind mis-centering parameters calibrated
      directly from the inner core of ``xi_{c lambda}(R)`` or ``P_sat``.
    - ``"none"``: Well-centered baseline (``f_mis = 0``).

    Attributes:
        mode: Mis-centering calibration source.
        f_mis: Mis-centered cluster fraction in ``[0, 1]``.
        tau_mis: Dimensionless Gamma offset scale ``tau_mis = R_off_scale / R_lambda``.
        gamma_shape: Gamma distribution shape parameter ``k`` (default ``2.0`` for
            the standard Zhang et al. 2019 ``x exp(-x / tau_mis)`` prior).
        core_offset_phys_hiMpc: Optional physical offset scale in h^-1 Mpc used
            in ``"self_calibrated_core"`` mode (overrides ``tau_mis`` when set).
        r_off_max_over_rlam: Upper integration bound ``R_off / R_lambda`` for
            mis-centered quadrature.
        n_mis_quad: Number of Gauss-Legendre quadrature nodes on the mis-centered
            radial offset branch.
    """

    model_config = _STRICT_CFG

    mode: Literal["external_gamma_prior", "self_calibrated_core", "none"] = "external_gamma_prior"
    f_mis: float = Field(default=0.22, ge=0.0, le=1.0)
    tau_mis: float = Field(default=0.18, gt=0.0, le=2.0)
    gamma_shape: float = Field(default=2.0, gt=0.5, le=10.0)
    core_offset_phys_hiMpc: float | None = Field(default=None, gt=0.0)
    r_off_max_over_rlam: float = Field(default=2.0, gt=0.2, le=5.0)
    n_mis_quad: int = Field(default=9, ge=3, le=64)

    def quadrature_nodes(self, r_lam_phys_hiMpc: float) -> tuple[FloatArray, FloatArray]:
        """Return ``(R_off_phys_hiMpc, weights)`` quadrature nodes summing to unity."""
        if self.mode == "none" or self.f_mis <= 0.0:
            return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

        r_lam = max(float(r_lam_phys_hiMpc), 0.1)
        if self.mode == "self_calibrated_core" and self.core_offset_phys_hiMpc is not None:
            tau_eff = max(self.core_offset_phys_hiMpc / r_lam, 1e-4)
        else:
            tau_eff = self.tau_mis

        u01, w01 = _gl_01(self.n_mis_quad)
        x_max = self.r_off_max_over_rlam
        x_nodes = np.maximum(x_max * u01, 1e-6)
        pdf_x = np.asarray(
            stats.gamma.pdf(x_nodes, a=self.gamma_shape, scale=tau_eff),
            dtype=np.float64,
        )
        raw_w = pdf_x * (x_max * w01)
        w_sum = float(np.sum(raw_w))
        if w_sum <= 0.0:
            return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

        w_mis = self.f_mis * (raw_w / w_sum)
        r_nodes = x_nodes * r_lam
        if self.f_mis >= 1.0:
            return r_nodes, w_mis

        all_r = np.concatenate([np.array([0.0], dtype=np.float64), r_nodes])
        all_w = np.concatenate([np.array([1.0 - self.f_mis], dtype=np.float64), w_mis])
        return all_r, all_w


class SkyMaskAttenuationConfig(BaseModel):
    """Blind multiplicative sky-mask attenuation and footprint retention configuration.

    Models masked-aperture richness attenuation (and ``scaleval`` residuals) for
    clusters passing ``f_mask < f_mask_max`` (default ``0.20``) via a lognormal
    multiplicative factor ``ln m ~ N(mu_ln_m, sigma_ln_m^2)`` evaluated with
    Gauss-Hermite quadrature, multiplied by the blind footprint retention
    fraction ``f_ret``.

    Attributes:
        enabled: Toggle sky-mask attenuation and footprint retention.
        mu_ln_m: Mean of ``ln m`` for retained clusters passing ``f_mask < f_mask_max``.
        sigma_ln_m: Standard deviation of ``ln m`` for retained clusters.
        f_ret: Blind footprint retention fraction passing ``f_mask < f_mask_max``.
        f_mask_max: Masked-area quality cut (redMaPPer default ``0.20``).
        n_gh_nodes: Number of Gauss-Hermite quadrature nodes for ``ln m``.
    """

    model_config = _STRICT_CFG

    enabled: bool = True
    mu_ln_m: float = Field(default=-0.015, ge=-1.0, le=0.5)
    sigma_ln_m: float = Field(default=0.025, ge=0.0, le=1.0)
    f_ret: float = Field(default=0.96, gt=0.0, le=1.0)
    f_mask_max: float = Field(default=0.20, gt=0.0, le=1.0)
    n_gh_nodes: int = Field(default=7, ge=3, le=32)

    def retention_fraction(self) -> float:
        """Return effective footprint retention fraction in ``(0, 1]``."""
        return float(self.f_ret) if self.enabled else 1.0

    def quadrature_nodes(self) -> tuple[FloatArray, FloatArray]:
        """Return multiplicative attenuation nodes ``(m_nodes, weights)`` summing to 1."""
        if not self.enabled:
            return np.array([1.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
        if self.sigma_ln_m <= 0.0:
            return (
                np.array([math.exp(self.mu_ln_m)], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
            )
        z_gh, p_gh = _gh_std_normal(self.n_gh_nodes)
        m_nodes = np.exp(self.mu_ln_m + self.sigma_ln_m * z_gh)
        return np.asarray(m_nodes, dtype=np.float64), p_gh


class HostRecoveryConfig(BaseModel):
    """Master configuration for blind 3D host recovery and conditional exceedance probability.

    Attributes:
        satellite_profile: Blind satellite radial profile settings.
        red_fraction: Blind radial red-sequence fraction ``f_red(R, z)``.
        miscentering: Optical mis-centering prior ``P(R_off)``.
        sky_mask: Blind sky-mask lognormal attenuation and retention fraction.
        photoz_config: Color-stretch Student-t photometric-redshift configuration.
        sigma_coh: Coherent fractional host richness dispersion (default ``0.125``).
        include_binomial_scatter: Include finite-member binomial scatter
            ``lambda_tr * A * (1 - A)`` alongside ``sigma_coh``.
        use_photoz_scatter: Marginalize over photo-z quadrature nodes ``Delta z_q``.
            Set ``False`` for centered zero-photo-z diagnostic limits.
        overlap_result: Optional precomputed ``NeighborOverlapResult`` from
            ``selection/neighbor_overlap.py``.
        chisq_max: Red-sequence color chi-squared cut (redMaPPer default ``20.0``).
        n_colors: Number of red-sequence color degrees of freedom (default ``3``).
        alpha_lum: Faint-end Schechter luminosity-function slope (default ``-1.0``).
        lval_reference: Reference luminosity threshold ``L_ref`` in units of ``L_*``.
        rsig_hiMpc: Physical radial boundary taper width ``r_sigma`` in h^-1 Mpc.
        r_scale_filter_hiMpc: redMaPPer NFW radial filter scale radius in h^-1 Mpc.
        r_core_filter_hiMpc: redMaPPer NFW radial filter flat-core radius in h^-1 Mpc.
        blue_color_chisq_offset: Additional ``chi^2`` offset for blue-cloud cluster
            galaxies relative to the red sequence.
        b_eff_default: Effective luminosity-normalized background density
            ``b / phi_RM`` used when no redMaPPer ``parfile``/``bkgfile`` or custom
            callable is supplied.
        n_r_quad: Radial Gauss-Legendre quadrature order for satellite projection.
        n_phi_quad: Azimuthal Gauss-Legendre quadrature order on ``[0, pi]`` when
            ``R_off > 0``.
        n_chi_quad: 1D quadrature order per color axis for ``(eps_par, eps_perp^2)``.
        n_mag_quad: Magnitude quadrature order when integrating redMaPPer ``bkgfile``.
    """

    model_config = _STRICT_ARBITRARY_CFG

    satellite_profile: SatelliteProfileConfig = Field(default_factory=SatelliteProfileConfig)
    red_fraction: RedFractionConfig = Field(default_factory=RedFractionConfig)
    miscentering: MiscenteringConfig = Field(default_factory=MiscenteringConfig)
    sky_mask: SkyMaskAttenuationConfig = Field(default_factory=SkyMaskAttenuationConfig)
    photoz_config: PhotoZColorStretchConfig = Field(default_factory=PhotoZColorStretchConfig)
    sigma_coh: float = Field(default=0.125, ge=0.0, le=1.0)
    include_binomial_scatter: bool = True
    use_photoz_scatter: bool = True
    overlap_result: NeighborOverlapResult | None = None
    chisq_max: float = Field(default=20.0, gt=1.0)
    n_colors: int = Field(default=3, ge=1, le=12)
    alpha_lum: float = Field(default=-1.0, gt=-3.0, lt=2.0)
    lval_reference: float = Field(default=0.2, gt=0.0, le=5.0)
    rsig_hiMpc: float = Field(default=0.05, gt=0.0, le=1.0)
    r_scale_filter_hiMpc: float = Field(default=0.15, gt=0.0, le=2.0)
    r_core_filter_hiMpc: float = Field(default=0.10, gt=0.0, le=1.0)
    blue_color_chisq_offset: float = Field(default=12.0, ge=0.0)
    b_eff_default: float = Field(default=0.35, gt=0.0)
    n_r_quad: int = Field(default=20, ge=6, le=128)
    n_phi_quad: int = Field(default=12, ge=4, le=64)
    n_chi_quad: int = Field(default=10, ge=4, le=32)
    n_mag_quad: int = Field(default=12, ge=4, le=64)

    @model_validator(mode="after")
    def _validate_filter_radii(self) -> HostRecoveryConfig:
        if self.r_core_filter_hiMpc >= self.r_scale_filter_hiMpc:
            raise ValueError("r_core_filter_hiMpc must be strictly smaller than r_scale_filter_hiMpc")
        return self


# ---------------------------------------------------------------------------
# Satellite profiles and optional CLensPy mass-to-scale-radius helper
# ---------------------------------------------------------------------------


def projected_satellite_profile(
    r_phys_hiMpc: FloatArray | float,
    r_s_phys_hiMpc: float,
    r_trunc_phys_hiMpc: float,
    *,
    profile_type: Literal["truncated_nfw", "einasto"] = "truncated_nfw",
    einasto_alpha: float = 0.20,
    n_los_quad: int = 24,
) -> FloatArray:
    """Evaluate the unnormalized 3D-truncated projected satellite surface density ``Sigma_sat(r)``.

    Integrates either the 3D-truncated NFW density ``[x (1 + x)^2]^{-1}`` or the
    3D-truncated Einasto density ``exp(-(2 / alpha_E) * (x^{alpha_E} - 1))`` along
    the line of sight inside the spherical boundary ``r_3D <= r_trunc``.

    Args:
        r_phys_hiMpc: Projected physical radius ``r`` in h^-1 Mpc.
        r_s_phys_hiMpc: Physical scale radius ``r_{s,sat}`` in h^-1 Mpc (> 0).
        r_trunc_phys_hiMpc: Spherical truncation radius ``r_trunc`` in h^-1 Mpc (> 0).
        profile_type: ``"truncated_nfw"`` or ``"einasto"``.
        einasto_alpha: Einasto shape exponent ``alpha_E`` (> 0).
        n_los_quad: Gauss-Legendre quadrature order along the positive line-of-sight chord.

    Returns:
        Non-negative projected density matching the shape of ``r_phys_hiMpc`` (zero for
        ``r >= r_trunc``).
    """
    if r_s_phys_hiMpc <= 0.0 or r_trunc_phys_hiMpc <= 0.0:
        raise ValueError("r_s_phys_hiMpc and r_trunc_phys_hiMpc must be strictly positive")
    if einasto_alpha <= 0.0:
        raise ValueError("einasto_alpha must be strictly positive")

    r_arr = np.asarray(r_phys_hiMpc, dtype=np.float64)
    orig_shape = r_arr.shape
    r_flat = np.abs(r_arr.ravel())
    out = np.zeros_like(r_flat, dtype=np.float64)

    inside = r_flat < float(r_trunc_phys_hiMpc)
    if not np.any(inside):
        return out.reshape(orig_shape)

    r_in = np.maximum(r_flat[inside], 1e-6 * float(r_s_phys_hiMpc))
    u01, w01 = _gl_01(n_los_quad)
    l_max = np.sqrt(np.maximum(float(r_trunc_phys_hiMpc) ** 2 - r_in * r_in, 0.0))
    l_mat = l_max[:, None] * u01[None, :]
    r_3d = np.sqrt(r_in[:, None] ** 2 + l_mat * l_mat)
    x_3d = np.maximum(r_3d / float(r_s_phys_hiMpc), 1e-6)

    if profile_type == "truncated_nfw":
        rho_3d = 1.0 / (x_3d * (1.0 + x_3d) ** 2)
    elif profile_type == "einasto":
        arg = -(2.0 / float(einasto_alpha)) * (np.power(x_3d, float(einasto_alpha)) - 1.0)
        rho_3d = np.exp(np.clip(arg, -700.0, 700.0))
    else:
        raise ValueError(f"Unsupported profile_type: {profile_type!r}")

    out[inside] = 2.0 * l_max * (rho_3d @ w01)
    return out.reshape(orig_shape)


@timed
def satellite_scale_radius_from_halo_mass(
    M_200m_hiMsun: FloatArray | float,
    z_eff: float,
    *,
    c_sat: FloatArray | float | None = None,
    c_sat_boost: float = 1.0,
    cosmo_bundle: CosmologyBundle | None = None,
    cosmo: FlatLambdaCDM | None = None,
    sigma_8: float | None = None,
    n_s: float | None = None,
) -> FloatArray:
    """Optional cosmology-dependent helper mapping ``M_200m`` to physical ``r_{s,sat}`` via ``CLensPy``.

    Evaluates ``r_{s,sat} = R_{200m,phys}(M_200m, z) / c_sat`` in the specified
    fiducial or trial flat-LCDM cosmology using ``CLensPy``'s ``R_200m`` and
    Duffy (2008) concentration relation when ``c_sat`` is omitted.

    Args:
        M_200m_hiMsun: Spherical-overdensity halo mass(es) ``M_200m`` in h^-1 Msun.
        z_eff: Effective cluster redshift.
        c_sat: Optional explicit satellite concentration(s) ``c_sat > 0``.
        c_sat_boost: Multiplicative ratio ``c_sat / c_dm`` applied when using
            ``duffy08`` (default ``1.0``).
        cosmo_bundle: Optional pre-built ``CosmologyBundle`` wrapping ``CLensPy``.
        cosmo: Optional ``astropy.cosmology.FlatLambdaCDM`` instance (used if
            ``cosmo_bundle`` is ``None``).
        sigma_8: Optional ``sigma_8`` paired with ``cosmo``.
        n_s: Optional ``n_s`` paired with ``cosmo``.

    Returns:
        Physical satellite scale radius ``r_{s,sat}`` in h^-1 Mpc matching
        ``M_200m_hiMsun`` shape.
    """
    m_arr = np.asarray(M_200m_hiMsun, dtype=np.float64)
    if np.any(m_arr <= 0.0):
        raise ValueError("M_200m_hiMsun must be strictly positive")

    if cosmo_bundle is not None:
        bundle = cosmo_bundle
    elif cosmo is not None:
        bundle = cosmology_bundle_from_astropy(cosmo, sigma_8=sigma_8, n_s=n_s)
    else:
        bundle = get_cosmology_bundle(CosmologyConfig())

    r200_com = bundle.r200m_comoving_hiMpc(m_arr)
    r200_phys = r200_com / (1.0 + float(z_eff))
    if c_sat is None:
        c_dm = np.asarray(duffy08(m_arr, float(z_eff), mass_def="200m"), dtype=np.float64)
        c_eff = np.maximum(float(c_sat_boost) * c_dm, 0.2)
    else:
        c_eff = np.asarray(c_sat, dtype=np.float64)
        if np.any(c_eff <= 0.0):
            raise ValueError("c_sat must be strictly positive")
    return np.asarray(r200_phys / c_eff, dtype=np.float64)


# ---------------------------------------------------------------------------
# Internal redMaPPer / analytic membership kernel evaluators
# ---------------------------------------------------------------------------


def _compress_discrete_pmf(
    grid: FloatArray,
    pmf: FloatArray,
    *,
    max_bins: int = 32,
    prob_floor: float = 1e-7,
) -> tuple[FloatArray, FloatArray]:
    """Compress a non-negative 1D PMF into at most ``max_bins + 1`` exact-mean support nodes."""
    p = np.maximum(np.asarray(pmf, dtype=np.float64), 0.0)
    tot = float(np.sum(p))
    if tot <= 0.0:
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    p /= tot

    p0 = float(p[0])
    tail_idx = np.flatnonzero(p[1:] > prob_floor) + 1
    if tail_idx.size == 0:
        return np.array([float(grid[0])], dtype=np.float64), np.array([1.0], dtype=np.float64)

    if tail_idx.size <= max_bins:
        if p0 > prob_floor:
            nodes = np.concatenate([grid[:1], grid[tail_idx]])
            weights = np.concatenate([np.array([p0], dtype=np.float64), p[tail_idx]])
        else:
            nodes = grid[tail_idx]
            weights = p[tail_idx]
        weights = weights / float(np.sum(weights))
        return np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64)

    # Group positive-tail cells into quantile-balanced bins preserving exact cell means.
    g_tail = grid[tail_idx]
    p_tail = p[tail_idx]
    cdf_tail = np.cumsum(p_tail) / float(np.sum(p_tail))
    q_edges = np.linspace(0.0, 1.0, max_bins + 1)
    bin_ids = np.clip(np.searchsorted(q_edges[1:], cdf_tail, side="left"), 0, max_bins - 1)

    nodes_list: list[float] = []
    weights_list: list[float] = []
    if p0 > prob_floor:
        nodes_list.append(float(grid[0]))
        weights_list.append(p0)
    for b in range(max_bins):
        mask = bin_ids == b
        if np.any(mask):
            wb = float(np.sum(p_tail[mask]))
            if wb > 0.0:
                nodes_list.append(float(np.sum(p_tail[mask] * g_tail[mask]) / wb))
                weights_list.append(wb)
    w_arr = np.asarray(weights_list, dtype=np.float64)
    w_arr /= float(np.sum(w_arr))
    return np.asarray(nodes_list, dtype=np.float64), w_arr


def _eval_membership_given_sigma_nfw(
    lam_u_rad: FloatArray,
    delta_s_arr: FloatArray,
    cfg: HostRecoveryConfig,
    *,
    b_eff_fn: Callable[[FloatArray], FloatArray] | float | None,
    z_eff: float,
    rm_cfg: RedmapperConfigLike | None,
    zredstr: RedSequenceParLike | None,
    bkg: RedmapperBackgroundLike | None,
    da_hiMpc: float | None,
    cosmo_bundle: CosmologyBundle | None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate color- and luminosity-averaged ``p_mem`` for red and blue satellites.

    Returns ``(p_red, p_blue)`` each of shape ``(n_ds, n_rad)`` where ``n_ds`` is
    the length of ``delta_s_arr`` and ``n_rad`` is the length of ``lam_u_rad``.
    """
    ep, et2, w_col = _color_space_quadrature(cfg.n_colors, cfg.n_chi_quad)
    # Shape: (n_ds, n_col_nodes)
    chi2_red = (ep[None, :] - delta_s_arr[:, None]) ** 2 + et2[None, :]
    chi2_blue = chi2_red + float(cfg.blue_color_chisq_offset)

    # Full redMaPPer parfile + bkgfile magnitude integration path.
    if zredstr is not None and bkg is not None:
        if da_hiMpc is not None:
            da_val = float(da_hiMpc)
        elif cosmo_bundle is not None:
            da_val = float(cosmo_bundle.da_hiMpc(float(z_eff)))
        else:
            bundle = get_cosmology_bundle(CosmologyConfig())
            da_val = float(bundle.da_hiMpc(float(z_eff)))
        s_mpc = (math.pi / 180.0) * da_val
        inv_s_mpc2 = 1.0 / max(s_mpc * s_mpc, 1e-30)

        m_star = float(zredstr.mstar(float(z_eff)))
        lval_ref = float(rm_cfg.lval_reference) if rm_cfg is not None else cfg.lval_reference
        limmag = float(rm_cfg.limmag_catalog) if rm_cfg is not None else 23.56
        chisq_cut = float(rm_cfg.chisq_max) if rm_cfg is not None else cfg.chisq_max
        alpha_l = float(getattr(zredstr, "alpha", cfg.alpha_lum))
        n_col_eff = int(getattr(zredstr, "ncol", cfg.n_colors))

        max_mag = m_star - 2.5 * math.log10(lval_ref)
        m_lo = max(m_star - 3.5, 12.2)
        m_hi = max_mag + 0.25
        # Split Gauss-Legendre quadrature cleanly at max_mag so the sharp theta_i(m) taper
        # across max_mag never loses ~6% of the bound-richness Schechter integral [m_lo, max_mag].
        n_main = max(cfg.n_mag_quad, 8)
        n_tail = 4
        u_main, w_main = _gl_01(n_main)
        u_tail, w_tail = _gl_01(n_tail)
        m_main = m_lo + (max_mag - m_lo) * u_main
        dm_main = (max_mag - m_lo) * w_main
        m_tail = max_mag + (m_hi - max_mag) * u_tail
        dm_tail = (m_hi - max_mag) * w_tail
        m_nodes = np.concatenate([m_main, m_tail])
        dm_w = np.concatenate([dm_main, dm_tail])

        z_idx = int(zredstr.zindex(float(z_eff)))
        m_idx = int(zredstr.lumrefmagindex(max_mag))
        lum_norm = float(zredstr.lumnorm[m_idx, z_idx])
        phi_m = redmapper_schechter_luminosity_filter(m_nodes, m_star, alpha_lum=alpha_l, lum_norm=lum_norm)
        m_err = np.full_like(m_nodes, 0.04, dtype=np.float64)
        theta_i = redmapper_luminosity_taper(m_nodes, m_err, max_mag, limmag)
        # Normalize Schechter weights strictly over the bound-richness luminosity range m <= max_mag
        # (L >= L_ref) so adding the soft faint buffer [max_mag, m_hi] never dilutes A_lambda.
        w_m = phi_m * dm_w
        w_ref_sum = float(np.sum(w_m[:n_main]))
        if w_ref_sum > 0.0:
            w_m = w_m / w_ref_sum

        def _avg_over_color_and_mag(chi2_mat: FloatArray) -> FloatArray:
            n_ds, n_c = chi2_mat.shape
            rho_c = redmapper_color_chisq_density(chi2_mat, n_colors=n_col_eff)
            valid_c = (chi2_mat <= chisq_cut) & (rho_c > 0.0)
            out = np.zeros((n_ds, lam_u_rad.size), dtype=np.float64)
            for im in range(m_nodes.size):
                if w_m[im] <= 0.0 or theta_i[im] <= 0.0:
                    continue
                m_rep = np.full(chi2_mat.size, float(m_nodes[im]), dtype=np.float64)
                sig_g = np.asarray(
                    bkg.sigma_g_lookup(float(z_eff), chi2_mat.ravel(), m_rep),
                    dtype=np.float64,
                ).reshape(chi2_mat.shape)
                # Empty bright-magnitude background cells in redMaPPer bkg.fit carry +inf/NaN
                # sentinels meaning zero background density (b_phys = 0 => p_mem = 1, NOT 0!).
                b_phys = np.where(np.isfinite(sig_g) & (sig_g >= 0.0), sig_g * inv_s_mpc2, 0.0)
                u_cm = np.where(valid_c, rho_c * float(phi_m[im]), 0.0)
                num = u_cm[:, :, None] * lam_u_rad[None, None, :]
                denom = num + b_phys[:, :, None]
                pm = np.where((num > 0.0) & (denom > 0.0), num / np.maximum(denom, 1e-30), 0.0)
                out += float(w_m[im] * theta_i[im]) * np.einsum("c,dcr->dr", w_col, pm)
            return out

        return _avg_over_color_and_mag(chi2_red), _avg_over_color_and_mag(chi2_blue)

    # Fast blind analytic / callable path.
    chisq_cut = cfg.chisq_max
    rho_red = redmapper_color_chisq_density(chi2_red, n_colors=cfg.n_colors)
    rho_blue = redmapper_color_chisq_density(chi2_blue, n_colors=cfg.n_colors)

    if callable(b_eff_fn):
        b_red = np.maximum(np.asarray(b_eff_fn(chi2_red), dtype=np.float64), 0.0)
        b_blue = np.maximum(np.asarray(b_eff_fn(chi2_blue), dtype=np.float64), 0.0)
    else:
        b_scalar = cfg.b_eff_default if b_eff_fn is None else max(float(b_eff_fn), 0.0)
        b_red = np.full(chi2_red.shape, b_scalar, dtype=np.float64)
        b_blue = np.full(chi2_blue.shape, b_scalar, dtype=np.float64)

    num_r = rho_red[:, :, None] * lam_u_rad[None, None, :]
    den_r = num_r + b_red[:, :, None]
    pm_r = np.where((chi2_red[:, :, None] <= chisq_cut) & (den_r > 0.0), num_r / np.maximum(den_r, 1e-30), 0.0)
    p_red = np.einsum("c,dcr->dr", w_col, pm_r)

    num_b = rho_blue[:, :, None] * lam_u_rad[None, None, :]
    den_b = num_b + b_blue[:, :, None]
    pm_b = np.where((chi2_blue[:, :, None] <= chisq_cut) & (den_b > 0.0), num_b / np.maximum(den_b, 1e-30), 0.0)
    p_blue = np.einsum("c,dcr->dr", w_col, pm_b)

    return np.asarray(p_red, dtype=np.float64), np.asarray(p_blue, dtype=np.float64)


# ---------------------------------------------------------------------------
# Core @timed API
# ---------------------------------------------------------------------------


@timed
def evaluate_host_recovery_mean(
    lambda_tr: float,
    z_eff: float,
    lambda_cut: float,
    cfg: HostRecoveryConfig,
    *,
    R_off_phys_hiMpc: FloatArray | float = 0.0,
    delta_z: FloatArray | float = 0.0,
    color_coord: ColorStretchCoordinate | None = None,
    sigma_c_fallback: float = 0.025,
    b_eff_fn: Callable[[FloatArray], FloatArray] | float | None = None,
    rm_cfg: RedmapperConfigLike | None = None,
    zredstr: RedSequenceParLike | None = None,
    bkg: RedmapperBackgroundLike | None = None,
    da_hiMpc: float | None = None,
    cosmo_bundle: CosmologyBundle | None = None,
) -> FloatArray:
    """Evaluate strictly blind 3D host recovery ``A_lambda^3D(R_off, Delta z | lambda_tr, z; lambda_cut)``.

    Integrates redMaPPer's matched-filter membership probability and smooth
    radial boundary taper over the satellite radial profile, red/blue color mix
    ``f_red(R, z)``, and non-central color-space offset induced by ``Delta z`` at
    fixed threshold aperture ``R_cut = R_lambda(lambda_cut)``.

    Works identically with live redMaPPer ``parfile`` + ``bkgfile`` objects or
    with fast analytic / callable effective backgrounds.

    Args:
        lambda_tr: Intrinsic host richness ``lambda_tr > 0``.
        z_eff: True cluster redshift.
        lambda_cut: Fixed selection threshold richness defining ``R_cut``.
        cfg: Validated ``HostRecoveryConfig``.
        R_off_phys_hiMpc: Physical mis-centering offset(s) ``R_off`` in h^-1 Mpc.
        delta_z: Photometric-redshift offset(s) ``Delta z = z_lam - z``.
        color_coord: Optional standalone Fisher ``ColorStretchCoordinate`` mapping
            ``Delta z -> Delta s``.
        sigma_c_fallback: Fallback local color-redshift uncertainty ``sigma_c``
            used only when ``color_coord`` is ``None``.
        b_eff_fn: Optional luminosity-normalized background density ``b / phi_RM``
            as a non-negative float or callable of ``chi^2`` (analytic path).
        rm_cfg: Optional live redMaPPer config protocol object.
        zredstr: Optional live redMaPPer ``RedSequenceColorPar`` protocol object.
        bkg: Optional live redMaPPer ``Background`` protocol object.
        da_hiMpc: Optional angular diameter distance ``D_A(z)`` in h^-1 Mpc for
            the ``bkgfile`` path.
        cosmo_bundle: Optional ``CosmologyBundle`` supplying ``D_A(z)`` if
            ``bkgfile`` is used without ``da_hiMpc``.

    Returns:
        Mean 3D host recovery ``A_lambda^3D`` in ``[0, 1.03]`` (matching Paper I's
        ``A_max = 1.03`` cap when soft faint-end luminosity or outer-shell scatter
        elevates recovered richness slightly above unity), matching the broadcast
        shape of ``(R_off_phys_hiMpc, delta_z)``.

    Raises:
        ValueError: If ``lambda_tr <= 0``, ``lambda_cut <= 0``, or ``R_off < 0``.
    """
    if lambda_tr <= 0.0:
        raise ValueError(f"lambda_tr must be positive, got {lambda_tr}")
    if lambda_cut <= 0.0:
        raise ValueError(f"lambda_cut must be positive, got {lambda_cut}")

    r_off_b, dz_b = np.broadcast_arrays(
        np.asarray(R_off_phys_hiMpc, dtype=np.float64),
        np.asarray(delta_z, dtype=np.float64),
    )
    if np.any(r_off_b < 0.0):
        raise ValueError("R_off_phys_hiMpc must be non-negative")

    r_cut = _r_lambda_phys_hiMpc(lambda_cut)
    rsig = float(rm_cfg.rsig) if rm_cfg is not None else cfg.rsig_hiMpc

    # Build normalized radial satellite quadrature nodes in physical h^-1 Mpc.
    sat_cfg = cfg.satellite_profile
    r_s_sat = sat_cfg.scale_radius_phys_hiMpc(lambda_tr, z_eff)
    r_trunc = sat_cfg.truncation_radius_phys_hiMpc(lambda_tr, z_eff)
    f_bcg = sat_cfg.bcg_weight(lambda_tr)

    u_r, w_r01 = _gl_01(cfg.n_r_quad)
    r_nodes = np.maximum(r_trunc * u_r, 1e-5 * r_trunc)
    sig_sat = projected_satellite_profile(
        r_nodes,
        r_s_sat,
        r_trunc,
        profile_type=sat_cfg.profile_type,
        einasto_alpha=sat_cfg.einasto_alpha,
    )
    w_r = (2.0 * math.pi * r_nodes * sig_sat) * (r_trunc * w_r01)
    w_r_sum = float(np.sum(w_r))
    if w_r_sum <= 0.0:
        w_r = np.full_like(r_nodes, 1.0 / r_nodes.size)
    else:
        w_r = w_r / w_r_sum

    f_red_sat = cfg.red_fraction.evaluate(r_nodes, z_eff)
    f_red_bcg = float(cfg.red_fraction.evaluate(0.0, z_eff))

    # Map unique Delta z values to color-stretch offsets Delta s.
    r_off_flat = r_off_b.ravel()
    dz_flat = dz_b.ravel()
    unique_dz, dz_inv = np.unique(dz_flat, return_inverse=True)
    if color_coord is not None:
        unique_ds = np.asarray(
            color_coord.delta_s(float(z_eff) + unique_dz, float(z_eff)),
            dtype=np.float64,
        )
    else:
        unique_ds = unique_dz / max(float(sigma_c_fallback), 1e-6)

    unique_roff, roff_inv = np.unique(r_off_flat, return_inverse=True)
    u_phi, w_phi01 = _gl_01(cfg.n_phi_quad)
    cos_phi = np.cos(math.pi * u_phi)

    # Evaluate A_lambda^3D for each unique R_off simultaneously across all unique Delta s.
    a_table = np.empty((unique_roff.size, unique_dz.size), dtype=np.float64)
    for ir, r_off_val in enumerate(unique_roff):
        ro = float(r_off_val)
        if ro <= 1e-12:
            r_ap_sat = r_nodes
            sat_weights = (1.0 - f_bcg) * w_r
            f_red_pts = f_red_sat
        else:
            r_ap_2d = np.sqrt(
                np.maximum(
                    r_nodes[:, None] ** 2 + ro * ro - 2.0 * ro * r_nodes[:, None] * cos_phi[None, :],
                    0.0,
                )
            )
            r_ap_sat = r_ap_2d.ravel()
            sat_weights = ((1.0 - f_bcg) * (w_r[:, None] * w_phi01[None, :])).ravel()
            f_red_pts = np.broadcast_to(f_red_sat[:, None], r_ap_2d.shape).ravel()

        if f_bcg > 0.0:
            r_ap_all = np.concatenate([np.array([ro], dtype=np.float64), r_ap_sat])
            w_all = np.concatenate([np.array([f_bcg], dtype=np.float64), sat_weights])
            f_red_all = np.concatenate([np.array([f_red_bcg], dtype=np.float64), f_red_pts])
        else:
            r_ap_all = r_ap_sat
            w_all = sat_weights
            f_red_all = f_red_pts

        sig_nfw = redmapper_nfw_radial_filter(
            r_ap_all,
            r_cut,
            r_scale_hiMpc=cfg.r_scale_filter_hiMpc,
            r_core_hiMpc=cfg.r_core_filter_hiMpc,
        )
        theta_r = redmapper_radial_taper(r_ap_all, r_cut, rsig_hiMpc=rsig)
        lam_u_rad = float(lambda_cut) * sig_nfw

        p_red, p_blue = _eval_membership_given_sigma_nfw(
            lam_u_rad,
            unique_ds,
            cfg,
            b_eff_fn=b_eff_fn,
            z_eff=z_eff,
            rm_cfg=rm_cfg,
            zredstr=zredstr,
            bkg=bkg,
            da_hiMpc=da_hiMpc,
            cosmo_bundle=cosmo_bundle,
        )
        w_red = w_all * theta_r * f_red_all
        w_blue = w_all * theta_r * (1.0 - f_red_all)
        a_table[ir] = np.clip(
            np.einsum("dr,r->d", p_red, w_red) + np.einsum("dr,r->d", p_blue, w_blue),
            0.0,
            1.03,
        )

    out = a_table[roff_inv, dz_inv].reshape(r_off_b.shape)
    return np.asarray(out, dtype=np.float64)


@timed
def evaluate_host_richness_exceedance(
    deficit_grid: FloatArray | float,
    lambda_tr: float,
    z_eff: float,
    lambda_cut: float,
    cfg: HostRecoveryConfig,
    *,
    color_coord: ColorStretchCoordinate | None = None,
    overlap_result: NeighborOverlapResult | None = None,
    sigma_c_fallback: float = 0.025,
    b_eff_fn: Callable[[FloatArray], FloatArray] | float | None = None,
    rm_cfg: RedmapperConfigLike | None = None,
    zredstr: RedSequenceParLike | None = None,
    bkg: RedmapperBackgroundLike | None = None,
    da_hiMpc: float | None = None,
    cosmo_bundle: CosmologyBundle | None = None,
) -> FloatArray:
    """Evaluate conditional host-member exceedance probability ``P(lambda_1h >= Delta | lambda_tr, z; lambda_cut)``.

    Marginalizes ``A_lambda^3D`` over:
    1. Color-stretch Student-t photometric-redshift quadrature nodes ``Delta z_q``;
    2. Optical mis-centering offsets ``R_off``;
    3. Discrete Analytic Delta s neighbor-overlap loss mixture ``P_ov(L | lambda_tr, z)``
       and BCG percolation completeness ``C_{perc-cen}`` when ``overlap_result`` is
       supplied (either via argument or on ``cfg.overlap_result``);
    4. Blind sky-mask lognormal attenuation ``m`` and footprint retention ``f_ret``;
    5. Binomial member sampling scatter plus coherent halo dispersion ``sigma_coh``.

    Args:
        deficit_grid: Richness deficit value(s) ``Delta = lambda_cut - lambda_2h``.
        lambda_tr: Intrinsic host richness ``lambda_tr > 0``.
        z_eff: True cluster redshift.
        lambda_cut: Fixed selection threshold richness defining ``R_cut``.
        cfg: Validated ``HostRecoveryConfig``.
        color_coord: Optional standalone Fisher ``ColorStretchCoordinate`` for
            photo-z quadrature.
        overlap_result: Optional ``NeighborOverlapResult`` overriding
            ``cfg.overlap_result``.
        sigma_c_fallback: Fallback ``sigma_c`` if ``color_coord`` is ``None``.
        b_eff_fn: Optional analytic/callable background density ``b / phi_RM``.
        rm_cfg: Optional live redMaPPer config protocol object.
        zredstr: Optional live redMaPPer ``RedSequenceColorPar`` protocol object.
        bkg: Optional live redMaPPer ``Background`` protocol object.
        da_hiMpc: Optional angular diameter distance ``D_A(z)`` in h^-1 Mpc.
        cosmo_bundle: Optional ``CosmologyBundle`` for the ``bkgfile`` path.

    Returns:
        Conditional exceedance probability ``P(lambda_1h >= Delta | lambda_tr, z; lambda_cut)``
        in ``[0, 1]`` matching the shape of ``deficit_grid``.

    Raises:
        ValueError: If ``lambda_tr <= 0`` or ``lambda_cut <= 0``.
    """
    if lambda_tr <= 0.0:
        raise ValueError(f"lambda_tr must be positive, got {lambda_tr}")
    if lambda_cut <= 0.0:
        raise ValueError(f"lambda_cut must be positive, got {lambda_cut}")

    def_arr = np.asarray(deficit_grid, dtype=np.float64)
    orig_shape = def_arr.shape
    def_flat = def_arr.ravel()

    # 1. Photo-z quadrature nodes (Delta z_q, w_q).
    if cfg.use_photoz_scatter:
        if color_coord is not None:
            dz_nodes, w_dz = photoz_quadrature_nodes(lambda_tr, z_eff, color_coord, cfg.photoz_config)
        else:
            pzc = cfg.photoz_config
            gl_x, gl_w = np.polynomial.legendre.leggauss(pzc.n_quad)
            u_nodes = pzc.u_max * gl_x
            raw_w = gl_w * stats.t.pdf(u_nodes, df=pzc.nu_t)
            w_dz = np.asarray(raw_w / np.sum(raw_w), dtype=np.float64)
            sig_s = pzc.sigma_s_20 * (max(float(lambda_tr), 1.0) / pzc.lambda_pivot) ** pzc.gamma_s
            dz_nodes = np.asarray((pzc.mu_s + sig_s * u_nodes) * float(sigma_c_fallback), dtype=np.float64)
    else:
        dz_nodes = np.array([0.0], dtype=np.float64)
        w_dz = np.array([1.0], dtype=np.float64)

    # 2. Mis-centering quadrature nodes (R_off_m, w_m).
    r_cut = _r_lambda_phys_hiMpc(lambda_cut)
    roff_nodes, w_roff = cfg.miscentering.quadrature_nodes(r_cut)

    # Base 2D grid A_0(m, q) over (R_off, Delta z).
    r_mesh, dz_mesh = np.meshgrid(roff_nodes, dz_nodes, indexing="ij")
    a_base = evaluate_host_recovery_mean(
        lambda_tr,
        z_eff,
        lambda_cut,
        cfg,
        R_off_phys_hiMpc=r_mesh,
        delta_z=dz_mesh,
        color_coord=color_coord,
        sigma_c_fallback=sigma_c_fallback,
        b_eff_fn=b_eff_fn,
        rm_cfg=rm_cfg,
        zredstr=zredstr,
        bkg=bkg,
        da_hiMpc=da_hiMpc,
        cosmo_bundle=cosmo_bundle,
    ).ravel()
    w_base = (w_roff[:, None] * w_dz[None, :]).ravel()

    # 3. Discrete Analytic Delta s neighbor-overlap mixture P_ov(L) and BCG completeness.
    ov = overlap_result if overlap_result is not None else cfg.overlap_result
    c_bcg_perc = 1.0
    if ov is not None and ov.mode != "none":
        lam_grid = ov.lambda_host_grid
        lam_clip = float(np.clip(lambda_tr, float(lam_grid[0]), float(lam_grid[-1])))
        if lam_grid.size == 1:
            pmf_interp = ov.pmf_1h[0]
            c_bcg_perc = float(ov.bcg_mask_completeness[0])
        else:
            idx_hi = int(np.searchsorted(lam_grid, lam_clip, side="right"))
            idx_hi = min(max(idx_hi, 1), lam_grid.size - 1)
            idx_lo = idx_hi - 1
            frac = (lam_clip - float(lam_grid[idx_lo])) / max(
                float(lam_grid[idx_hi] - lam_grid[idx_lo]), 1e-12
            )
            pmf_interp = (1.0 - frac) * ov.pmf_1h[idx_lo] + frac * ov.pmf_1h[idx_hi]
            c_bcg_perc = float(
                (1.0 - frac) * ov.bcg_mask_completeness[idx_lo]
                + frac * ov.bcg_mask_completeness[idx_hi]
            )
        l_nodes, w_ov = _compress_discrete_pmf(ov.L_grid, pmf_interp)
        att_ov = np.exp(-l_nodes)
    else:
        att_ov = np.array([1.0], dtype=np.float64)
        w_ov = np.array([1.0], dtype=np.float64)

    # 4. Sky-mask lognormal attenuation and footprint retention.
    m_nodes, w_mask = cfg.sky_mask.quadrature_nodes()
    f_ret_tot = cfg.sky_mask.retention_fraction() * float(np.clip(c_bcg_perc, 0.0, 1.0))

    # Combine multiplicative factors (overlap x sky mask) first, then multiply base A_0.
    mult_factors = (att_ov[:, None] * m_nodes[None, :]).ravel()
    w_mult = (w_ov[:, None] * w_mask[None, :]).ravel()

    a_eff = (a_base[:, None] * mult_factors[None, :]).ravel()
    w_tot = (w_base[:, None] * w_mult[None, :]).ravel()
    w_tot /= max(float(np.sum(w_tot)), 1e-30)

    # 5. Binomial + coherent scatter Gaussian exceedance probability P(lambda_1h >= Delta).
    mu_1h = float(lambda_tr) * a_eff
    var_bin = (
        float(lambda_tr) * np.clip(a_eff, 0.0, 1.0) * np.clip(1.0 - a_eff, 0.0, 1.0)
        if cfg.include_binomial_scatter
        else np.zeros_like(mu_1h)
    )
    var_coh = (cfg.sigma_coh * mu_1h) ** 2
    sig_1h = np.sqrt(np.maximum(var_bin + var_coh, 0.0))

    # Vectorized evaluation over deficit_grid (chunked only if huge to keep peak RAM tiny).
    out_flat = np.empty(def_flat.size, dtype=np.float64)
    zero_sig = sig_1h <= 1e-12
    pos_def = def_flat > 0.0

    # For Delta <= 0, non-negative lambda_1h always satisfies lambda_1h >= Delta given retention.
    out_flat[~pos_def] = f_ret_tot

    if np.any(pos_def):
        d_pos = def_flat[pos_def]
        if np.all(zero_sig):
            # Exact Heaviside step limit.
            cond_mat = (mu_1h[:, None] >= d_pos[None, :]).astype(np.float64)
            out_flat[pos_def] = f_ret_tot * (w_tot @ cond_mat)
        else:
            acc = np.zeros(d_pos.size, dtype=np.float64)
            if np.any(zero_sig):
                acc += w_tot[zero_sig] @ (mu_1h[zero_sig, None] >= d_pos[None, :]).astype(np.float64)
            nz = ~zero_sig
            if np.any(nz):
                mu_nz = mu_1h[nz]
                sig_nz = sig_1h[nz]
                w_nz = w_tot[nz]
                # Chunk over d_pos to bound temporary array memory.
                chunk = 256
                for start in range(0, d_pos.size, chunk):
                    end = min(start + chunk, d_pos.size)
                    z_arg = (mu_nz[:, None] - d_pos[None, start:end]) / sig_nz[:, None]
                    acc[start:end] += np.einsum("n,nk->k", w_nz, special.ndtr(z_arg))
            out_flat[pos_def] = f_ret_tot * np.clip(acc, 0.0, 1.0)

    return np.asarray(np.clip(out_flat, 0.0, 1.0).reshape(orig_shape), dtype=np.float64)


__all__ = [
    "HostRecoveryConfig",
    "MiscenteringConfig",
    "RedFractionConfig",
    "SatelliteProfileConfig",
    "SkyMaskAttenuationConfig",
    "evaluate_host_recovery_mean",
    "evaluate_host_richness_exceedance",
    "projected_satellite_profile",
    "satellite_scale_radius_from_halo_mass",
]
