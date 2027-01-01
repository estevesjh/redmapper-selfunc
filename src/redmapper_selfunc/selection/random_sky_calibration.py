"""Step-1 blind random-sky calibration at fixed threshold apertures R_lambda(lambda_cut).

Implements the strictly blind random-sky calibration stage of ``redmapper-selfunc``:

1. Strict blind sightline input schema (``RandomSkySightlineSample``) forbidding any
   simulation truth fields.
2. Blind polynomial redshift detrending (``detrend_random_richness_vs_redshift``) to
   remove deterministic redshift-gradient variance inside wide slices.
3. Swappable disjoint-pair LSS extrapolation (``CosmologyDependentLssConfig`` backed by
   ``CLensPy`` nonlinear or linear matter correlations, or ``CosmologyFreeExpPLConfig``
   using an empirical exponentially cut power law with zero cosmological dependence).
4. Exact 1D FFT Cox-Levy + 1-bias Log-Normal PDF evaluation combining single-galaxy
   halos (``SingleGalaxyJumpDistribution``) with a discrete tempered-stable/Gamma
   galaxy-group jump measure.
5. Blind Multinomial MLE calibration (``calibrate_random_sky_cox_levy``) separating
   single-galaxy halos, galaxy groups, and correlated LSS directly from the observed
   1-point distribution P(lambda_rnd).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.dataclasses import dataclass
from scipy.optimize import minimize
from scipy.special import gammainc

from redmapper_selfunc.cosmology.background import (
    CosmologyBundle,
    cosmology_bundle_from_astropy,
    get_cosmology_bundle,
)
from redmapper_selfunc.selection.single_galaxy_jump_kernel import (
    SingleGalaxyJumpDistribution,
    single_galaxy_characteristic_exponent,
    single_galaxy_moments,
)
from redmapper_selfunc.survey.aperture import R_lambda_hiMpc
from redmapper_selfunc.utils.run_config import CosmologyConfig
from redmapper_selfunc.utils.timing import timed

if TYPE_CHECKING:
    from redmapper_selfunc.selection.sightline_distributions import CoxLevyLogNormalKernelConfig

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

_ARRAY_CFG = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

_GH32_CACHE: tuple[FloatArray, FloatArray] | None = None
_GL5_CACHE: tuple[FloatArray, FloatArray] | None = None
_HIST_EDGES_CACHE: FloatArray | None = None
_UNIT_DISC_CACHE: dict[int, tuple[FloatArray, FloatArray, FloatArray, FloatArray]] = {}


def _get_gh32_nodes() -> tuple[FloatArray, FloatArray]:
    """Return cached 32-node Gauss-Hermite weights and standard-normal abscissae."""
    global _GH32_CACHE
    if _GH32_CACHE is None:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
        _GH32_CACHE = (
            np.asarray(gh_w / math.sqrt(math.pi), dtype=np.float64),
            np.asarray(math.sqrt(2.0) * gh_x, dtype=np.float64),
        )
    return _GH32_CACHE


def _get_gl5_nodes() -> tuple[FloatArray, FloatArray]:
    """Return cached 5-node Gauss-Legendre abscissae on [-1, 1] and normalized weights."""
    global _GL5_CACHE
    if _GL5_CACHE is None:
        gl_x, gl_w = np.polynomial.legendre.leggauss(5)
        _GL5_CACHE = (
            np.asarray(gl_x, dtype=np.float64),
            np.asarray(0.5 * gl_w, dtype=np.float64),
        )
    return _GL5_CACHE


def _get_hist_edges() -> FloatArray:
    """Return cached adaptive richness histogram bin edges covering [0, 200]."""
    global _HIST_EDGES_CACHE
    if _HIST_EDGES_CACHE is None:
        _HIST_EDGES_CACHE = np.concatenate(
            [
                np.array([0.0, 0.025], dtype=np.float64),
                np.arange(0.25, 10.01, 0.25, dtype=np.float64),
                np.arange(10.5, 20.01, 0.5, dtype=np.float64),
                np.arange(21.0, 40.01, 1.0, dtype=np.float64),
                np.arange(42.5, 60.01, 2.5, dtype=np.float64),
                np.array([200.0], dtype=np.float64),
            ]
        )
    return _HIST_EDGES_CACHE


def _get_unit_disc_pairs(n_mc: int) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return deterministic Monte Carlo point pairs (x1, y1, x2, y2) on two unit discs."""
    cached = _UNIT_DISC_CACHE.get(n_mc)
    if cached is not None:
        return cached
    rng = np.random.default_rng(20270101)
    u1 = np.sqrt(rng.uniform(0.0, 1.0, n_mc))
    t1 = rng.uniform(0.0, 2.0 * math.pi, n_mc)
    u2 = np.sqrt(rng.uniform(0.0, 1.0, n_mc))
    t2 = rng.uniform(0.0, 2.0 * math.pi, n_mc)
    coords = (
        np.asarray(u1 * np.cos(t1), dtype=np.float64),
        np.asarray(u1 * np.sin(t1), dtype=np.float64),
        np.asarray(u2 * np.cos(t2), dtype=np.float64),
        np.asarray(u2 * np.sin(t2), dtype=np.float64),
    )
    _UNIT_DISC_CACHE[n_mc] = coords
    return coords


def _coerce_1d_float_array(val: Any, name: str) -> FloatArray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    return arr


class RandomSkySightlineSample(BaseModel):
    """Strictly blind random-sky observables measured at fixed threshold lambda_cut.

    Enforces ``extra="forbid"`` so simulation truth fields (such as ``M200m``,
    ``halo_uid``, ``lam_tr``, or ``z_cos``) are rejected automatically.

    Attributes:
        lambda_cut: Fixed selection threshold richness defining R_cut.
        z_min: Lower redshift edge of the slice (inclusive).
        z_max: Upper redshift edge of the slice (exclusive).
        z_rnd: Redshift of each random sightline, shape ``(n_sightlines,)``.
        lambda_rnd: Raw non-negative random-sky richness at R_cut, shape ``(n_sightlines,)``.
        sum_w2: Optional observable single-galaxy weight-squared sum per sightline.
        lambda_rnd_pair: Optional disjoint-aperture partner richness at R_cal (NaN where unmatched).
        r_cal_over_rcut: Disjoint calibration separation ratio R_cal / R_cut (strictly > 2).
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, validate_assignment=True)

    lambda_cut: float = Field(gt=0.0)
    z_min: float = Field(ge=0.0)
    z_max: float = Field(gt=0.0)
    z_rnd: FloatArray
    lambda_rnd: FloatArray
    sum_w2: FloatArray | None = None
    lambda_rnd_pair: FloatArray | None = None
    r_cal_over_rcut: float = Field(default=2.6, gt=2.0, le=20.0)

    @field_validator("z_rnd", "lambda_rnd", mode="before")
    @classmethod
    def _coerce_required_arrays(cls, v: Any) -> FloatArray:
        return _coerce_1d_float_array(v, "sightline array")

    @field_validator("sum_w2", "lambda_rnd_pair", mode="before")
    @classmethod
    def _coerce_optional_arrays(cls, v: Any) -> FloatArray | None:
        if v is None:
            return None
        return _coerce_1d_float_array(v, "optional sightline array")

    @model_validator(mode="after")
    def _validate_sample_consistency(self) -> RandomSkySightlineSample:
        if self.z_max <= self.z_min:
            raise ValueError(f"z_max ({self.z_max}) must exceed z_min ({self.z_min})")
        n = int(self.z_rnd.size)
        if n < 10:
            raise ValueError(f"Require at least 10 random sightlines, got {n}")
        if self.lambda_rnd.size != n:
            raise ValueError(
                f"lambda_rnd length ({self.lambda_rnd.size}) does not match z_rnd length ({n})"
            )
        if not np.all(np.isfinite(self.z_rnd)):
            raise ValueError("z_rnd must contain only finite values")
        if not np.all(np.isfinite(self.lambda_rnd)) or np.any(self.lambda_rnd < 0.0):
            raise ValueError("lambda_rnd must be finite and non-negative")
        if self.sum_w2 is not None:
            if self.sum_w2.size != n:
                raise ValueError(f"sum_w2 length ({self.sum_w2.size}) does not match z_rnd length ({n})")
            if not np.all(np.isfinite(self.sum_w2)) or np.any(self.sum_w2 < 0.0):
                raise ValueError("sum_w2 must be finite and non-negative")
        if self.lambda_rnd_pair is not None:
            if self.lambda_rnd_pair.size != n:
                raise ValueError(
                    f"lambda_rnd_pair length ({self.lambda_rnd_pair.size}) does not match z_rnd ({n})"
                )
            finite_pair = self.lambda_rnd_pair[np.isfinite(self.lambda_rnd_pair)]
            if finite_pair.size < 10:
                raise ValueError("lambda_rnd_pair must contain at least 10 finite paired sightlines")
            if np.any(finite_pair < 0.0):
                raise ValueError("Finite entries in lambda_rnd_pair must be non-negative")
        return self


@dataclass(config=_ARRAY_CFG)
class RedshiftDetrendResult:
    """Blind polynomial redshift detrending result for random-sky richnesses.

    Attributes:
        z_pivot: Mean sightline redshift used to center the polynomial fit.
        poly_coeffs: Polynomial coefficients in descending powers of ``(z - z_pivot)``.
        lambda_bar_z: Smooth mean trend ``lambda_bar(z)`` evaluated at ``z_rnd``.
        residuals: Detrended primary residuals ``lambda_rnd - lambda_bar(z)``.
        pair_residuals: Optional detrended disjoint-pair residuals (NaN where unmatched).
    """

    z_pivot: float
    poly_coeffs: FloatArray
    lambda_bar_z: FloatArray
    residuals: FloatArray
    pair_residuals: FloatArray | None


def detrend_random_richness_vs_redshift(
    z_rnd: FloatArray,
    lambda_rnd: FloatArray,
    *,
    lambda_rnd_pair: FloatArray | None = None,
    poly_deg: int = 2,
) -> RedshiftDetrendResult:
    """Fit a blind polynomial trend lambda_bar(z) and return detrended residuals.

    Removes deterministic redshift-gradient variance inside wide redshift slices
    (such as 0.50 <= z < 0.65) before computing within-z variance and disjoint-pair
    LSS covariance.

    Args:
        z_rnd: Random-sightline redshifts, shape ``(n,)``.
        lambda_rnd: Primary random-sky richnesses, shape ``(n,)``.
        lambda_rnd_pair: Optional disjoint-aperture partner richnesses, shape ``(n,)``.
        poly_deg: Polynomial degree for the blind mean trend (default 2, quadratic).

    Returns:
        A ``RedshiftDetrendResult`` with centered coefficients and detrended residuals.

    Raises:
        ValueError: If ``poly_deg < 0`` or fewer than ``poly_deg + 1`` finite points exist.
    """
    if poly_deg < 0:
        raise ValueError(f"poly_deg must be non-negative, got {poly_deg}")
    z_a = np.asarray(z_rnd, dtype=np.float64)
    y_a = np.asarray(lambda_rnd, dtype=np.float64)
    ok = np.isfinite(z_a) & np.isfinite(y_a)
    if int(np.sum(ok)) <= poly_deg:
        raise ValueError(f"Need > {poly_deg} finite sightlines for degree-{poly_deg} detrending")

    z_pivot = float(np.mean(z_a[ok]))
    zc = z_a - z_pivot
    coeffs = np.asarray(np.polyfit(zc[ok], y_a[ok], poly_deg), dtype=np.float64)
    lam_bar = np.asarray(np.polyval(coeffs, zc), dtype=np.float64)
    res = np.asarray(y_a - lam_bar, dtype=np.float64)

    pair_res: FloatArray | None = None
    if lambda_rnd_pair is not None:
        yp = np.asarray(lambda_rnd_pair, dtype=np.float64)
        pair_res = np.where(np.isfinite(yp), yp - lam_bar, np.nan)

    return RedshiftDetrendResult(
        z_pivot=z_pivot,
        poly_coeffs=coeffs,
        lambda_bar_z=lam_bar,
        residuals=res,
        pair_residuals=pair_res,
    )


class CosmologyDependentLssConfig(BaseModel):
    """Cosmology-dependent disjoint-pair LSS extrapolation backed by ``CLensPy``.

    Note:
        Evaluated in the caller's fiducial cosmology (either a ``CosmologyConfig`` or
        an ``astropy.cosmology.FlatLambdaCDM`` instance) when calibrating at fixed
        cosmology, or evaluated live during cosmological parameter inference.

    Attributes:
        mode: Discriminator literal ``"cosmology_dependent"``.
        cosmology: Fiducial ``CosmologyConfig`` or Astropy ``FlatLambdaCDM``.
        sigma_8: Optional ``sigma_8`` override when ``cosmology`` is a ``FlatLambdaCDM``.
        n_s: Optional ``n_s`` override when ``cosmology`` is a ``FlatLambdaCDM``.
        power_spectrum: Matter power spectrum used by ``CLensPy`` (``"nonlinear"`` or ``"linear"``).
        exclusion_mass_hiMsun: Halo mass scale in h^-1 Msun setting r_excl = 2 R_200m(m, z).
        apply_halo_exclusion: Whether to zero xi_mm(r) for r < r_excl.
        sigma_z_los: Core line-of-sight window width sigma_z in Delta z / (1 + z).
        wing_fraction: Optional weight of a broader second Gaussian line-of-sight wing.
        wing_sigma_ratio: Width multiplier sigma_{z,wing} / sigma_z when ``wing_fraction > 0``.
        n_mc_pairs: Deterministic Monte Carlo sample count for the 2D double-disc integral.
        n_pi_nodes: Gauss-Legendre node count for line-of-sight projection up to pi_max.
        pi_max_hiMpc: Upper comoving line-of-sight integration cap in h^-1 Mpc.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, validate_assignment=True)

    mode: Literal["cosmology_dependent"] = "cosmology_dependent"
    cosmology: CosmologyConfig | FlatLambdaCDM = Field(default_factory=CosmologyConfig)
    sigma_8: float | None = Field(default=None, gt=0.30, lt=1.50)
    n_s: float | None = Field(default=None, gt=0.70, lt=1.20)
    power_spectrum: Literal["nonlinear", "linear"] = "nonlinear"
    exclusion_mass_hiMsun: float = Field(default=1.0e13, gt=0.0)
    apply_halo_exclusion: bool = True
    sigma_z_los: float = Field(default=0.055, gt=0.001, lt=0.5)
    wing_fraction: float = Field(default=0.0, ge=0.0, lt=1.0)
    wing_sigma_ratio: float = Field(default=2.0, gt=1.0, le=10.0)
    n_mc_pairs: int = Field(default=25000, ge=1000, le=200000)
    n_pi_nodes: int = Field(default=64, ge=16, le=256)
    pi_max_hiMpc: float = Field(default=400.0, gt=20.0, le=1200.0)


class CosmologyFreeExpPLConfig(BaseModel):
    """Cosmology-free 3D exponentially cut power-law LSS extrapolation.

    Removes ``P(k)``, ``S_8``, the halo mass function, and halo bias completely by
    convolving ``xi_lss(r) = (r / r_0)^(-gamma) * exp(-r / r_cut)`` with the exact
    same double-disc and line-of-sight projection window used in cosmology-dependent
    mode. When ``sigma_pi_hiMpc`` is ``None``, a fixed flat ``Omega_m0 = 0.30``
    geometric distance conversion maps ``sigma_z_los`` to comoving ``h^-1 Mpc``;
    supplying an explicit ``sigma_pi_hiMpc`` removes even that geometric distance
    conversion.

    Attributes:
        mode: Discriminator literal ``"cosmology_free_exppl"``.
        r0_hiMpc: Pivot comoving correlation scale r_0 in h^-1 Mpc.
        gamma: 3D power-law correlation slope gamma (0.5 < gamma < 2.95).
        r_cut_hiMpc: Large-scale exponential cutoff length r_cut in h^-1 Mpc.
        r_excl_hiMpc: Optional small-scale exclusion radius in comoving h^-1 Mpc.
        sigma_z_los: Core line-of-sight window width sigma_z in Delta z / (1 + z).
        sigma_pi_hiMpc: Optional explicit comoving line-of-sight width in h^-1 Mpc
            (when set, eliminates even the fixed flat Omega_m0 = 0.30 geometric dchi/dz).
        wing_fraction: Optional weight of a broader second Gaussian line-of-sight wing.
        wing_sigma_ratio: Width multiplier sigma_{z,wing} / sigma_z when ``wing_fraction > 0``.
        n_mc_pairs: Deterministic Monte Carlo sample count for the 2D double-disc integral.
        n_pi_nodes: Gauss-Legendre node count for line-of-sight projection up to pi_max.
        pi_max_hiMpc: Upper comoving line-of-sight integration cap in h^-1 Mpc.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    mode: Literal["cosmology_free_exppl"] = "cosmology_free_exppl"
    r0_hiMpc: float = Field(default=10.0, gt=0.1, le=100.0)
    gamma: float = Field(default=1.63, gt=0.5, lt=2.95)
    r_cut_hiMpc: float = Field(default=60.0, gt=1.0, le=500.0)
    r_excl_hiMpc: float = Field(default=0.0, ge=0.0, le=20.0)
    sigma_z_los: float = Field(default=0.055, gt=0.001, lt=0.5)
    sigma_pi_hiMpc: float | None = Field(default=None, gt=5.0, le=1000.0)
    wing_fraction: float = Field(default=0.0, ge=0.0, lt=1.0)
    wing_sigma_ratio: float = Field(default=2.0, gt=1.0, le=10.0)
    n_mc_pairs: int = Field(default=25000, ge=1000, le=200000)
    n_pi_nodes: int = Field(default=64, ge=16, le=256)
    pi_max_hiMpc: float = Field(default=400.0, gt=20.0, le=1200.0)


LssExtrapolationConfig = Annotated[
    CosmologyDependentLssConfig | CosmologyFreeExpPLConfig,
    Field(discriminator="mode"),
]


@dataclass(config=_ARRAY_CFG)
class LssExtrapolationResult:
    """Result of extrapolating disjoint-aperture covariance back to zero separation.

    Attributes:
        mode: Active extrapolation mode (``"cosmology_dependent"`` or ``"cosmology_free_exppl"``).
        alpha_lss: Geometric extrapolation ratio ``xi^{WW}(0) / xi^{WW}(R_cal)``.
        xi_ww_0: Aperture-convolved 3D correlation at zero separation.
        xi_ww_cal: Aperture-convolved 3D correlation at R_cal.
        cov_lss_cal: Detrended empirical disjoint-aperture covariance at R_cal.
        var_lss: Extrapolated correlated-structure variance ``<lambda_lss, lambda_lss>``.
        sigma_lss_sq: Fractional LSS variance ``sigma_lss^2 = var_lss / lambda_rnd^2``.
        b_bar_lambda: Effective richness bias ``b_bar_lambda`` (``None`` in cosmology-free mode).
        cosmology_note: Explicit provenance note documenting fiducial vs. cosmology-free evaluation.
    """

    mode: Literal["cosmology_dependent", "cosmology_free_exppl"]
    alpha_lss: float
    xi_ww_0: float
    xi_ww_cal: float
    cov_lss_cal: float
    var_lss: float
    sigma_lss_sq: float
    b_bar_lambda: float | None
    cosmology_note: str


def _resolve_cosmology_bundle(cfg: CosmologyDependentLssConfig) -> CosmologyBundle:
    if isinstance(cfg.cosmology, FlatLambdaCDM):
        return cosmology_bundle_from_astropy(cfg.cosmology, sigma_8=cfg.sigma_8, n_s=cfg.n_s)
    c = cfg.cosmology
    if cfg.sigma_8 is not None or cfg.n_s is not None:
        c = CosmologyConfig(
            H0=c.H0,
            Omega_m0=c.Omega_m0,
            Omega_b0=c.Omega_b0,
            sigma_8=c.sigma_8 if cfg.sigma_8 is None else cfg.sigma_8,
            n_s=c.n_s if cfg.n_s is None else cfg.n_s,
        )
    return get_cosmology_bundle(c)


def _los_pair_weights(
    pi_nodes: FloatArray,
    d_pi_weights: FloatArray,
    sigma_pi_single: float,
    wing_fraction: float,
    wing_sigma_ratio: float,
) -> FloatArray:
    """Evaluate normalized self-convolved line-of-sight pair weights [w_z * w_z](pi)."""
    s1 = float(sigma_pi_single)
    f_w = float(wing_fraction)
    if f_w <= 0.0:
        sig_pair = math.sqrt(2.0) * s1
        kern = np.exp(-0.5 * (pi_nodes / sig_pair) ** 2) / sig_pair
    else:
        r_w = float(wing_sigma_ratio)
        s_cc = math.sqrt(2.0) * s1
        s_cw = math.sqrt(1.0 + r_w * r_w) * s1
        s_ww = math.sqrt(2.0) * r_w * s1
        kern = (
            ((1.0 - f_w) ** 2) * np.exp(-0.5 * (pi_nodes / s_cc) ** 2) / s_cc
            + 2.0 * f_w * (1.0 - f_w) * np.exp(-0.5 * (pi_nodes / s_cw) ** 2) / s_cw
            + (f_w**2) * np.exp(-0.5 * (pi_nodes / s_ww) ** 2) / s_ww
        )
    wts = d_pi_weights * kern
    return np.asarray(wts / max(float(np.sum(wts)), 1e-30), dtype=np.float64)


def _double_disc_project_3d_correlation(
    xi_3d_eval: Any,
    r_cut_com_hiMpc: float,
    r_cal_over_rcut: float,
    sigma_pi_single_hiMpc: float,
    *,
    wing_fraction: float,
    wing_sigma_ratio: float,
    n_mc_pairs: int,
    n_pi_nodes: int,
    pi_max_hiMpc: float,
) -> tuple[float, float]:
    """Convolve a 3D correlation xi(r) with [W_lambda * W_lambda] and [w_z * w_z]."""
    u_max = math.log(1.0 + float(pi_max_hiMpc) / 2.0)
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_pi_nodes)
    u_gl = 0.5 * u_max * (gl_x + 1.0)
    w_gl = 0.5 * u_max * gl_w
    pi_gl = 2.0 * (np.exp(u_gl) - 1.0)
    d_pi_w = w_gl * (2.0 * np.exp(u_gl))

    w_pi = _los_pair_weights(pi_gl, d_pi_w, sigma_pi_single_hiMpc, wing_fraction, wing_sigma_ratio)

    r_max_grid = max(60.0, (float(r_cal_over_rcut) + 3.0) * float(r_cut_com_hiMpc))
    r_grid = np.geomspace(1e-2, r_max_grid, 180, dtype=np.float64)
    r3d = np.sqrt(r_grid[:, None] ** 2 + pi_gl[None, :] ** 2)
    xi_3d = np.asarray(xi_3d_eval(r3d), dtype=np.float64)
    xi_proj = np.sum(xi_3d * w_pi[None, :], axis=1)

    x1, y1, x2, y2 = _get_unit_disc_pairs(n_mc_pairs)
    d0 = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) * float(r_cut_com_hiMpc)
    d_cal = np.sqrt((x1 - x2 - float(r_cal_over_rcut)) ** 2 + (y1 - y2) ** 2) * float(r_cut_com_hiMpc)

    xi_ww_0 = float(np.mean(np.interp(d0, r_grid, xi_proj)))
    xi_ww_cal = float(np.mean(np.interp(d_cal, r_grid, xi_proj)))
    return xi_ww_0, xi_ww_cal


@timed
def extrapolate_disjoint_pair_lss_variance(
    sample: RandomSkySightlineSample,
    lss_config: LssExtrapolationConfig | None = None,
    *,
    detrend_poly_deg: int = 2,
) -> LssExtrapolationResult:
    """Extrapolate detrended disjoint-aperture covariance at R_cal back to zero separation.

    Supports both ``CosmologyDependentLssConfig`` (using ``CLensPy`` nonlinear or linear
    matter correlations in the caller's fiducial cosmology) and ``CosmologyFreeExpPLConfig``
    (zero cosmological dependence).

    Args:
        sample: Blind ``RandomSkySightlineSample`` containing ``lambda_rnd_pair``.
        lss_config: Swappable LSS extrapolation configuration (defaults to
            ``CosmologyDependentLssConfig()``).
        detrend_poly_deg: Polynomial degree for blind redshift detrending.

    Returns:
        An ``LssExtrapolationResult`` containing ``alpha_lss``, ``var_lss``,
        ``sigma_lss_sq``, ``b_bar_lambda``, and ``cosmology_note``.

    Raises:
        ValueError: If ``sample.lambda_rnd_pair`` is ``None`` or extrapolation yields
            non-positive correlation at ``R_cal``.
    """
    if sample.lambda_rnd_pair is None:
        raise ValueError("extrapolate_disjoint_pair_lss_variance requires sample.lambda_rnd_pair")

    cfg: CosmologyDependentLssConfig | CosmologyFreeExpPLConfig = (
        CosmologyDependentLssConfig() if lss_config is None else lss_config
    )
    det = detrend_random_richness_vs_redshift(
        sample.z_rnd,
        sample.lambda_rnd,
        lambda_rnd_pair=sample.lambda_rnd_pair,
        poly_deg=detrend_poly_deg,
    )
    assert det.pair_residuals is not None
    ok = np.isfinite(det.pair_residuals)
    cov_lss_cal = float(np.mean(det.residuals[ok] * det.pair_residuals[ok]))
    lam_mean = float(np.mean(sample.lambda_rnd))
    z_eff = float(np.mean(sample.z_rnd))
    r_cut_com = float(R_lambda_hiMpc(sample.lambda_cut, z_eff))

    if isinstance(cfg, CosmologyDependentLssConfig):
        bundle = _resolve_cosmology_bundle(cfg)
        nonlinear = cfg.power_spectrum == "nonlinear"
        dchi_dz = bundle.dchi_dz_hiMpc(z_eff)
        sigma_pi_single = cfg.sigma_z_los * (1.0 + z_eff) * dchi_dz
        r_excl = (
            2.0 * bundle.r200m_comoving_hiMpc(cfg.exclusion_mass_hiMsun, z_eff)
            if cfg.apply_halo_exclusion
            else 0.0
        )

        def _xi_cosmo(r3d_hiMpc: FloatArray) -> FloatArray:
            xi_raw = bundle.xi_mm_hiMpc(r3d_hiMpc, z_eff, nonlinear=nonlinear)
            if r_excl > 0.0:
                return np.asarray(np.where(r3d_hiMpc < r_excl, 0.0, xi_raw), dtype=np.float64)
            return xi_raw

        xi_ww_0, xi_ww_cal = _double_disc_project_3d_correlation(
            _xi_cosmo,
            r_cut_com,
            sample.r_cal_over_rcut,
            sigma_pi_single,
            wing_fraction=cfg.wing_fraction,
            wing_sigma_ratio=cfg.wing_sigma_ratio,
            n_mc_pairs=cfg.n_mc_pairs,
            n_pi_nodes=cfg.n_pi_nodes,
            pi_max_hiMpc=cfg.pi_max_hiMpc,
        )
        if xi_ww_cal <= 0.0 or xi_ww_0 <= 0.0:
            raise ValueError(f"Non-positive projected correlation: xi(0)={xi_ww_0}, xi(R_cal)={xi_ww_cal}")
        alpha_lss = xi_ww_0 / xi_ww_cal
        var_lss = max(alpha_lss * cov_lss_cal, 0.0)
        sigma_lss_sq = var_lss / max(lam_mean * lam_mean, 1e-12)
        b_bar_lambda: float | None = math.sqrt(max(sigma_lss_sq / xi_ww_0, 0.0))
        c = bundle.config
        cosmology_note = (
            f"fiducial cosmology (H0={c.H0:.1f}, Omega_m0={c.Omega_m0:.3f}, "
            f"sigma_8={c.sigma_8:.3f}, {cfg.power_spectrum} P(k))"
        )
    else:
        if cfg.sigma_pi_hiMpc is not None:
            sigma_pi_single = float(cfg.sigma_pi_hiMpc)
            cosmology_note = (
                "cosmology-free ExpPL (zero P(k)/S_8/HMF/bias or geometric distance input; "
                "explicit sigma_pi_hiMpc)"
            )
        else:
            # Fixed flat Omega_m0 = 0.30 geometric dchi/dz in h^-1 Mpc (zero P(k)/S_8/HMF/bias)
            dchi_dz_geom = 2997.92458 / math.sqrt(0.30 * ((1.0 + z_eff) ** 3) + 0.70)
            sigma_pi_single = cfg.sigma_z_los * (1.0 + z_eff) * dchi_dz_geom
            cosmology_note = (
                "cosmology-free ExpPL (no P(k)/S_8/HMF/bias; "
                "fixed flat Omega_m0=0.30 geometric dchi/dz)"
            )
        r0 = float(cfg.r0_hiMpc)
        gamma_pl = float(cfg.gamma)
        r_cut_exp = float(cfg.r_cut_hiMpc)
        r_excl = float(cfg.r_excl_hiMpc)

        def _xi_exppl(r3d_hiMpc: FloatArray) -> FloatArray:
            r_safe = np.maximum(r3d_hiMpc, 1e-3)
            xi_raw = np.power(r_safe / r0, -gamma_pl) * np.exp(-r_safe / r_cut_exp)
            if r_excl > 0.0:
                return np.asarray(np.where(r3d_hiMpc < r_excl, 0.0, xi_raw), dtype=np.float64)
            return np.asarray(xi_raw, dtype=np.float64)

        xi_ww_0, xi_ww_cal = _double_disc_project_3d_correlation(
            _xi_exppl,
            r_cut_com,
            sample.r_cal_over_rcut,
            sigma_pi_single,
            wing_fraction=cfg.wing_fraction,
            wing_sigma_ratio=cfg.wing_sigma_ratio,
            n_mc_pairs=cfg.n_mc_pairs,
            n_pi_nodes=cfg.n_pi_nodes,
            pi_max_hiMpc=cfg.pi_max_hiMpc,
        )
        if xi_ww_cal <= 0.0 or xi_ww_0 <= 0.0:
            raise ValueError(f"Non-positive ExpPL correlation: xi(0)={xi_ww_0}, xi(R_cal)={xi_ww_cal}")
        alpha_lss = xi_ww_0 / xi_ww_cal
        var_lss = max(alpha_lss * cov_lss_cal, 0.0)
        sigma_lss_sq = var_lss / max(lam_mean * lam_mean, 1e-12)
        b_bar_lambda = None

    return LssExtrapolationResult(
        mode=cfg.mode,
        alpha_lss=float(alpha_lss),
        xi_ww_0=float(xi_ww_0),
        xi_ww_cal=float(xi_ww_cal),
        cov_lss_cal=float(cov_lss_cal),
        var_lss=float(var_lss),
        sigma_lss_sq=float(sigma_lss_sq),
        b_bar_lambda=b_bar_lambda,
        cosmology_note=cosmology_note,
    )


def discrete_tempered_group_jump_weights(
    dx: float,
    n_fft: int,
    alpha_grp: float,
    w_star_grp: float,
    *,
    w_min_grp: float | None = None,
    w_max_grp: float | None = None,
) -> FloatArray:
    """Build exact cell-integrated discrete galaxy-group Levy jump weights on ``k * dx``.

    Implements the canonical galaxy-group Levy jump measure

    ``nu_grp(dw) ~ w^(alpha_grp - 1) * exp(-w / w_star_grp) dw``

    for ``alpha_grp in (-0.75, 4.0]`` (tempered Gamma for ``alpha_grp > 0`` and
    tempered stable of index ``-alpha_grp`` for ``-0.75 < alpha_grp <= 0``). Uses
    exact richness-mass cell integration via ``scipy.special.gammainc(1 + alpha_grp, ...)``
    on ``[e_lo, e_hi]`` clipped to ``[w_min_grp, w_max_grp]``, normalized so that
    ``sum_{k >= 1} (k * dx) * nu_unit[k] == 1`` and ``nu_unit[0] == 0``.

    Args:
        dx: Uniform richness grid spacing Delta w > 0.
        n_fft: Full 1D FFT grid length (>= 4).
        alpha_grp: Canonical Levy power-law index in ``(-0.75, 4.0]``.
        w_star_grp: Exponential tempering scale ``w_{*,grp} > 0``.
        w_min_grp: Optional lower weight truncation (``>= 0``; ``None`` disables).
        w_max_grp: Optional upper rank-truncation weight (``> w_min_grp``; ``None`` disables).

    Returns:
        Unit-richness discrete Levy jump weights ``nu_unit`` of shape ``(n_fft,)``
        satisfying ``nu_unit[0] == 0`` and ``sum(x_grid * nu_unit) == 1``.

    Raises:
        ValueError: If grid, index, tempering scale, or truncation bounds are invalid or
            yield zero integrated mass.
    """
    if not (math.isfinite(dx) and dx > 0.0):
        raise ValueError(f"dx must be finite and positive, got {dx}")
    if n_fft < 4:
        raise ValueError(f"n_fft must be >= 4, got {n_fft}")
    if not (math.isfinite(alpha_grp) and -0.75 < alpha_grp <= 4.0):
        raise ValueError(f"alpha_grp must lie in (-0.75, 4.0], got {alpha_grp}")
    if not (math.isfinite(w_star_grp) and w_star_grp > 0.0):
        raise ValueError(f"w_star_grp must be finite and positive, got {w_star_grp}")

    lo_cut = 0.0 if w_min_grp is None else float(w_min_grp)
    if not (math.isfinite(lo_cut) and lo_cut >= 0.0):
        raise ValueError(f"w_min_grp must be finite and non-negative, got {w_min_grp}")
    if w_max_grp is not None:
        if not (math.isfinite(w_max_grp) and float(w_max_grp) > 0.0):
            raise ValueError(f"w_max_grp must be finite and positive, got {w_max_grp}")
        if float(w_max_grp) <= lo_cut:
            raise ValueError(f"w_max_grp ({w_max_grp}) must exceed w_min_grp ({lo_cut})")

    dx_f = float(dx)
    ws_f = float(w_star_grp)
    a_mass = 1.0 + float(alpha_grp)
    w_pos = np.arange(1, n_fft, dtype=np.float64) * dx_f
    edges_hi = (np.arange(1, n_fft, dtype=np.float64) + 0.5) * dx_f
    edges_lo = np.empty_like(edges_hi)
    edges_lo[0] = 0.0
    edges_lo[1:] = edges_hi[:-1]

    if lo_cut > 0.0:
        edges_lo = np.maximum(edges_lo, lo_cut)
        edges_hi = np.maximum(edges_hi, lo_cut)
    if w_max_grp is not None:
        hi_cut = float(w_max_grp)
        edges_lo = np.minimum(edges_lo, hi_cut)
        edges_hi = np.minimum(edges_hi, hi_cut)

    mass = np.maximum(gammainc(a_mass, edges_hi / ws_f) - gammainc(a_mass, edges_lo / ws_f), 0.0)
    total_mass = float(np.sum(mass))
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError(
            f"Galaxy-group jump measure has zero mass on grid "
            f"(alpha_grp={alpha_grp}, w_star_grp={w_star_grp}, "
            f"w_min_grp={w_min_grp}, w_max_grp={w_max_grp})"
        )

    nu_unit = np.zeros(n_fft, dtype=np.float64)
    nu_unit[1:] = (mass / total_mass) / w_pos
    return nu_unit


def _discrete_group_levy_measure_unit(
    x_grid: FloatArray,
    alpha_grp: float,
    w_star_grp: float,
    *,
    w_min_grp: float | None = None,
    w_max_grp: float | None = None,
) -> tuple[FloatArray, float, float]:
    """Build exact cell-integrated unit-mean galaxy-group measure and its 2nd/3rd moments."""
    dx = float(x_grid[1] - x_grid[0])
    nu_full = discrete_tempered_group_jump_weights(
        dx,
        int(x_grid.size),
        alpha_grp,
        w_star_grp,
        w_min_grp=w_min_grp,
        w_max_grp=w_max_grp,
    )
    xk = x_grid[1:]
    nu_k = nu_full[1:]
    w_eff_u = float(np.sum(nu_k * (xk * xk)))
    m3_u = float(np.sum(nu_k * (xk * xk * xk)))
    return nu_full, w_eff_u, m3_u


def _solve_w_star_for_group_variance(
    x_grid: FloatArray,
    alpha_grp: float,
    w_eff_target: float,
    *,
    w_min_grp: float | None = None,
    w_max_grp: float | None = None,
) -> tuple[float, FloatArray, float, float]:
    """Invert w_star_grp so discrete galaxy-group measure matches w_eff_target exactly."""
    w_star = max(float(w_eff_target) / max(float(alpha_grp) + 1.0, 0.10), 1e-3)
    nu_u, w2_u, m3_u = _discrete_group_levy_measure_unit(
        x_grid, alpha_grp, w_star, w_min_grp=w_min_grp, w_max_grp=w_max_grp
    )
    for _ in range(8):
        if abs(w2_u / max(w_eff_target, 1e-9) - 1.0) < 1e-6:
            break
        w_star = max(w_star * (w_eff_target / max(w2_u, 1e-9)), 1e-4)
        nu_u, w2_u, m3_u = _discrete_group_levy_measure_unit(
            x_grid, alpha_grp, w_star, w_min_grp=w_min_grp, w_max_grp=w_max_grp
        )
    return float(w_star), nu_u, w2_u, m3_u


def _lognormal_subordinator_nodes(sigma_lss_sq: float) -> FloatArray:
    """Return 32-node Gauss-Hermite Log-Normal LSS field draws Y with E[Y]=1, Var(Y)=sigma_lss^2."""
    _, gh32_z = _get_gh32_nodes()
    if sigma_lss_sq <= 1e-12:
        return np.ones_like(gh32_z, dtype=np.float64)
    s2 = math.log1p(float(sigma_lss_sq))
    s1 = math.sqrt(s2)
    return np.asarray(np.exp(s1 * gh32_z - 0.5 * s2), dtype=np.float64)


@dataclass(config=_ARRAY_CFG)
class CoxLevyPdfEvaluation:
    """Exact 1D FFT evaluation of the Cox-Levy + 1-bias Log-Normal random-sky PDF.

    Attributes:
        x_grid: Uniform richness grid ``x_n = n * dw``, shape ``(n_fft,)``.
        pmf: Normalized discrete probability mass function on ``x_grid``, shape ``(n_fft,)``.
        var_1g: Single-galaxy halo variance ``<lambda_rnd, lambda_rnd>_1g``.
        var_grp: Galaxy-group variance ``<lambda_rnd, lambda_rnd>_grp``.
        var_lss: Correlated-structure variance ``<lambda_lss, lambda_lss>``.
        mu3_grp: Galaxy-group third central moment ``<lambda_rnd, lambda_rnd, lambda_rnd>_grp``.
    """

    x_grid: FloatArray
    pmf: FloatArray
    var_1g: float
    var_grp: float
    var_lss: float
    mu3_grp: float


def evaluate_cox_levy_lognormal_pdf(
    jump_dist: SingleGalaxyJumpDistribution,
    lambda_rnd: float,
    f_1g: float,
    alpha_grp: float,
    w_star_grp: float,
    sigma_lss_sq: float,
    *,
    n_fft: int = 4096,
    w_min_grp: float = 0.0,
    w_max_grp: float | None = None,
    lambda_rnd_z_nodes: FloatArray | None = None,
    _psi_1g_unit_fft: ComplexArray | None = None,
) -> CoxLevyPdfEvaluation:
    """Evaluate the 1D FFT Cox-Levy + 1-bias Log-Normal random-sky distribution P(lambda_rnd).

    Combines the zero-parameter single-galaxy halo jump distribution ``p_1g(w)`` with a
    cell-integrated tempered-stable (``-0.75 < alpha_grp <= 0``) or tempered-Gamma
    (``0 < alpha_grp <= 4.0``) galaxy-group jump measure, subordinated by a 1-bias
    Log-Normal LSS density field whose fractional variance equals ``sigma_lss_sq``.

    Args:
        jump_dist: Precomputed blind ``SingleGalaxyJumpDistribution``.
        lambda_rnd: Mean random-sky richness in the slice.
        f_1g: Fraction of mean random-sky richness carried by single-galaxy halos in [0, 1].
        alpha_grp: Canonical galaxy-group Levy index in ``(-0.75, 4.0]``.
        w_star_grp: Galaxy-group exponential cutoff richness scale w_{*,grp} > 0.
        sigma_lss_sq: Fractional correlated-structure variance sigma_lss^2 >= 0.
        n_fft: Full 1D FFT grid length (even integer >= ``len(jump_dist.p_1g_pmf)``).
        w_min_grp: Lower galaxy-group jump truncation bound (>= 0).
        w_max_grp: Optional upper rank-truncation bound for galaxy-group jumps.
        lambda_rnd_z_nodes: Optional 5-node Gauss-Legendre redshift-trend values
            ``lambda_bar(z_q)`` to average across a redshift gradient inside the slice.

    Returns:
        A ``CoxLevyPdfEvaluation`` containing ``x_grid``, ``pmf``, and exact component
        variance and third-moment contributions.
    """
    if lambda_rnd < 0.0:
        raise ValueError(f"lambda_rnd must be non-negative, got {lambda_rnd}")
    if not (0.0 <= f_1g <= 1.0):
        raise ValueError(f"f_1g must lie in [0, 1], got {f_1g}")
    if not (-0.75 < alpha_grp <= 4.0):
        raise ValueError(f"alpha_grp must lie in (-0.75, 4.0], got {alpha_grp}")
    if w_star_grp <= 0.0:
        raise ValueError(f"w_star_grp must be positive, got {w_star_grp}")
    if sigma_lss_sq < 0.0:
        raise ValueError(f"sigma_lss_sq must be non-negative, got {sigma_lss_sq}")

    x_grid = np.arange(n_fft, dtype=np.float64) * jump_dist.dw
    psi_1g_unit = (
        single_galaxy_characteristic_exponent(jump_dist, 1.0, n_fft)
        if _psi_1g_unit_fft is None
        else _psi_1g_unit_fft
    )

    if (1.0 - f_1g) > 1e-9:
        nu_unit, w_eff_u, m3_u = _discrete_group_levy_measure_unit(
            x_grid,
            alpha_grp,
            w_star_grp,
            w_min_grp=w_min_grp,
            w_max_grp=w_max_grp,
        )
        psi_grp_unit = np.asarray(np.fft.rfft(nu_unit) - float(np.sum(nu_unit)), dtype=np.complex128)
    else:
        w_eff_u = 0.0
        m3_u = 0.0
        psi_grp_unit = np.zeros(n_fft // 2 + 1, dtype=np.complex128)

    gh32_wn, _ = _get_gh32_nodes()
    y_lss = _lognormal_subordinator_nodes(sigma_lss_sq)
    psi_unit_tot = float(f_1g) * psi_1g_unit + (1.0 - float(f_1g)) * psi_grp_unit

    if lambda_rnd_z_nodes is not None:
        _, gl5_wn = _get_gl5_nodes()
        z_lams = np.asarray(lambda_rnd_z_nodes, dtype=np.float64)
        if z_lams.shape != gl5_wn.shape:
            raise ValueError(f"lambda_rnd_z_nodes must have shape {gl5_wn.shape}, got {z_lams.shape}")
        pmf_mix = np.zeros(n_fft, dtype=np.float64)
        for lv, wv in zip(z_lams, gl5_wn, strict=True):
            cf_k = np.sum(gh32_wn[:, None] * np.exp((float(lv) * y_lss)[:, None] * psi_unit_tot[None, :]), axis=0)
            pmf_k = np.maximum(np.fft.irfft(cf_k, n=n_fft), 0.0)
            pmf_k /= max(float(np.sum(pmf_k)), 1e-30)
            pmf_mix += float(wv) * pmf_k
        pmf = pmf_mix / max(float(np.sum(pmf_mix)), 1e-30)
        lam_eff = float(np.sum(gl5_wn * z_lams))
    else:
        cf = np.sum(
            gh32_wn[:, None] * np.exp((float(lambda_rnd) * y_lss)[:, None] * psi_unit_tot[None, :]),
            axis=0,
        )
        pmf = np.maximum(np.fft.irfft(cf, n=n_fft), 0.0)
        pmf /= max(float(np.sum(pmf)), 1e-30)
        lam_eff = float(lambda_rnd)

    lam_1g = float(f_1g) * lam_eff
    lam_grp = (1.0 - float(f_1g)) * lam_eff
    _, var_1g, _ = single_galaxy_moments(jump_dist, lam_1g)
    var_grp = lam_grp * w_eff_u
    mu3_grp = lam_grp * m3_u
    var_lss = float(sigma_lss_sq) * (lam_eff * lam_eff)

    return CoxLevyPdfEvaluation(
        x_grid=x_grid,
        pmf=pmf,
        var_1g=float(var_1g),
        var_grp=float(var_grp),
        var_lss=float(var_lss),
        mu3_grp=float(mu3_grp),
    )


class RandomSkyCalibrationConfig(BaseModel):
    """Configuration for blind Step-1 random-sky Cox-Levy Multinomial MLE calibration.

    Attributes:
        lss: Swappable disjoint-pair LSS extrapolation configuration.
        detrend_poly_deg: Polynomial degree for blind redshift detrending.
        n_fft: 1D FFT richness grid length (even integer).
        use_z_mixing: Average the 1D FFT PDF across 5 Gauss-Legendre z-trend nodes.
        lock_variance: If ``True``, run the 2-parameter variance-locked hybrid fit
            (eliminating ``w_star_grp`` via the within-z variance or ``sum_w2`` identity).
        w_min_grp: Lower truncation bound for galaxy-group jumps (>= 0).
        w_max_grp: Optional upper rank-truncation bound for galaxy-group jumps.
        f_1g_bounds: Allowed ``(min, max)`` range for single-galaxy halo fraction f_1g.
        alpha_grp_bounds: Allowed ``(min, max)`` range for canonical galaxy-group index
            ``alpha_grp`` inside ``(-0.75, 4.0]``.
        w_star_grp_bounds: Allowed ``(min, max)`` range for cutoff scale w_{*,grp}.
        maxiter: Maximum Nelder-Mead iterations per multistart optimization.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    lss: LssExtrapolationConfig = Field(default_factory=CosmologyDependentLssConfig)
    detrend_poly_deg: int = Field(default=2, ge=0, le=4)
    n_fft: int = Field(default=4096, ge=256, le=32768)
    use_z_mixing: bool = True
    lock_variance: bool = False
    w_min_grp: float = Field(default=0.0, ge=0.0)
    w_max_grp: float | None = Field(default=None, gt=0.0)
    f_1g_bounds: tuple[float, float] = (0.15, 0.94)
    alpha_grp_bounds: tuple[float, float] = (-0.74, 4.0)
    w_star_grp_bounds: tuple[float, float] = (0.25, 25.0)
    maxiter: int = Field(default=250, ge=20, le=2000)

    @model_validator(mode="after")
    def _validate_bounds(self) -> RandomSkyCalibrationConfig:
        if (self.n_fft % 2) != 0:
            raise ValueError(f"n_fft must be even, got {self.n_fft}")
        if self.w_max_grp is not None and self.w_max_grp <= self.w_min_grp:
            raise ValueError(f"w_max_grp ({self.w_max_grp}) must exceed w_min_grp ({self.w_min_grp})")
        if not (0.0 < self.f_1g_bounds[0] < self.f_1g_bounds[1] < 1.0):
            raise ValueError(f"Invalid f_1g_bounds: {self.f_1g_bounds}")
        if not (-0.75 < self.alpha_grp_bounds[0] < self.alpha_grp_bounds[1] <= 4.0):
            raise ValueError(f"Invalid alpha_grp_bounds (require (-0.75, 4.0]): {self.alpha_grp_bounds}")
        if not (0.0 < self.w_star_grp_bounds[0] < self.w_star_grp_bounds[1]):
            raise ValueError(f"Invalid w_star_grp_bounds: {self.w_star_grp_bounds}")
        return self


@dataclass(config=_ARRAY_CFG)
class RandomSkyCalibrationResult:
    """Blind Step-1 random-sky calibration output at fixed threshold lambda_cut.

    Attributes:
        lambda_rnd: Mean random-sky richness in the slice.
        var_total: Within-z detrended total variance Var(lambda_rnd).
        var_1g: Single-galaxy halo variance ``<lambda_rnd, lambda_rnd>_1g``.
        var_grp: Galaxy-group variance ``<lambda_rnd, lambda_rnd>_grp``.
        var_lss: Correlated-structure variance ``<lambda_lss, lambda_lss>``.
        mu3_grp: Galaxy-group third central moment ``<lambda_rnd, lambda_rnd, lambda_rnd>_grp``.
        sigma_lss_sq: Fractional LSS variance ``sigma_lss^2 = var_lss / lambda_rnd^2``.
        b_bar_lambda: Effective richness bias ``b_bar_lambda`` (``None`` in cosmology-free mode).
        f_1g: Fitted single-galaxy halo richness fraction.
        alpha_grp: Fitted canonical galaxy-group Levy index in ``(-0.75, 4.0]``.
        w_star_grp: Fitted galaxy-group exponential cutoff scale w_{*,grp}.
        ks_stat: Two-sided Kolmogorov-Smirnov distance between model CDF and empirical CDF.
        tail_prob_ge15_model: Model upper-tail probability P(lambda_rnd >= 15).
        tail_prob_ge15_obs: Empirical upper-tail probability P(lambda_rnd >= 15).
        extrapolation_mode: Active LSS extrapolation mode.
        cosmology_note: Provenance note documenting fiducial vs. cosmology-free evaluation.
        x_grid: Uniform 1D FFT richness grid, shape ``(n_fft,)``.
        pmf_model: Fitted discrete model PMF on ``x_grid``, shape ``(n_fft,)``.
        neg_log_likelihood: Final Multinomial negative log-likelihood value.
        alpha_lss: Geometric LSS extrapolation factor xi^{WW}(0) / xi^{WW}(R_cal).
        var_pooled: Raw un-detrended slice variance (for redshift-gradient diagnostics).
        p_1g_grid: Single-galaxy jump weight centers ``w_grid`` used in the fit.
        p_1g_weights: Normalized single-galaxy jump PMF ``p_1g_pmf`` used in the fit.
        w_min_grp: Lower galaxy-group jump truncation used in the fit.
        w_max_grp: Optional upper galaxy-group rank truncation used in the fit.
    """

    lambda_rnd: float
    var_total: float
    var_1g: float
    var_grp: float
    var_lss: float
    mu3_grp: float
    sigma_lss_sq: float
    b_bar_lambda: float | None
    f_1g: float
    alpha_grp: float
    w_star_grp: float
    ks_stat: float
    tail_prob_ge15_model: float
    tail_prob_ge15_obs: float
    extrapolation_mode: Literal["cosmology_dependent", "cosmology_free_exppl"]
    cosmology_note: str
    x_grid: FloatArray
    pmf_model: FloatArray
    neg_log_likelihood: float
    alpha_lss: float
    var_pooled: float
    p_1g_grid: FloatArray
    p_1g_weights: FloatArray
    w_min_grp: float = 0.0
    w_max_grp: float | None = None

    def to_sightline_kernel_config_dict(
        self,
        *,
        w_max_grp: float | None = None,
    ) -> dict[str, Any]:
        """Return a dict matching Step 2's ``CoxLevyLogNormalKernelConfig`` schema.

        Uses the locked canonical convention
        ``nu_grp(dw) ~ w^(alpha_grp - 1) exp(-w / w_star_grp) dw`` with zero manual
        remapping required between Step 1 and Step 2.

        Args:
            w_max_grp: Optional upper rank-truncation richness override (defaults to
                ``self.w_max_grp``).

        Returns:
            Dictionary accepted directly by Step 2's ``CoxLevyLogNormalKernelConfig``.
        """
        return {
            "kernel_type": "cox_levy_lognormal",
            "alpha_grp": float(self.alpha_grp),
            "w_star_grp": float(self.w_star_grp),
            "f_1g": float(self.f_1g),
            "sigma_lss_sq": float(self.sigma_lss_sq),
            "p_1g_grid": [float(v) for v in self.p_1g_grid],
            "p_1g_weights": [float(v) for v in self.p_1g_weights],
            "w_min_grp": float(self.w_min_grp),
            "w_max_grp": self.w_max_grp if w_max_grp is None else float(w_max_grp),
        }

    def to_sightline_kernel_config(
        self,
        *,
        w_max_grp: float | None = None,
    ) -> CoxLevyLogNormalKernelConfig:
        """Build a validated Step-2 ``CoxLevyLogNormalKernelConfig`` directly from Step-1 calibration.

        Requires zero manual parameter remapping and enforces strict Pydantic
        validation via ``CoxLevyLogNormalKernelConfig``.

        Args:
            w_max_grp: Optional upper rank-truncation richness override (e.g., host
                richness ``lambda_h`` under richest-first percolation).

        Returns:
            Validated ``CoxLevyLogNormalKernelConfig`` ready for
            ``evaluate_sightline_distribution``.
        """
        from redmapper_selfunc.selection.sightline_distributions import CoxLevyLogNormalKernelConfig

        cfg_dict = self.to_sightline_kernel_config_dict(w_max_grp=w_max_grp)
        return CoxLevyLogNormalKernelConfig(
            f_1g=cfg_dict["f_1g"],
            alpha_grp=cfg_dict["alpha_grp"],
            w_star_grp=cfg_dict["w_star_grp"],
            sigma_lss_sq=cfg_dict["sigma_lss_sq"],
            p_1g_grid=cfg_dict["p_1g_grid"],
            p_1g_weights=cfg_dict["p_1g_weights"],
            w_min_grp=cfg_dict["w_min_grp"],
            w_max_grp=cfg_dict["w_max_grp"],
        )


def _bin_pmf_to_hist(x_grid: FloatArray, pmf: FloatArray, edges: FloatArray) -> FloatArray:
    """Integrate a discrete FFT PMF onto empirical histogram bins."""
    idx = np.clip(np.searchsorted(edges, x_grid, side="right") - 1, 0, edges.size - 2)
    out = np.bincount(idx, weights=pmf, minlength=edges.size - 1).astype(np.float64)
    out = np.maximum(out, 1e-15)
    out /= float(np.sum(out))
    return out


def _compute_pdf_diagnostics(
    samples: FloatArray,
    x_grid: FloatArray,
    pmf: FloatArray,
    dw: float,
) -> tuple[float, float, float]:
    """Return ``(ks_stat, tail_prob_ge15_model, tail_prob_ge15_obs)``."""
    cdf_mod = np.cumsum(pmf)
    s_sorted = np.sort(samples)
    ecdf = np.searchsorted(s_sorted, x_grid + 0.5 * dw, side="right") / float(s_sorted.size)
    ks_stat = float(np.max(np.abs(cdf_mod - ecdf)))
    p15_mod = float(np.sum(pmf[x_grid >= 15.0]))
    p15_obs = float(np.mean(samples >= 15.0))
    return ks_stat, p15_mod, p15_obs


@timed
def calibrate_random_sky_cox_levy(
    sample: RandomSkySightlineSample,
    jump_dist: SingleGalaxyJumpDistribution,
    config: RandomSkyCalibrationConfig | None = None,
    *,
    sigma_lss_sq_override: float | None = None,
) -> RandomSkyCalibrationResult:
    """Calibrate single-galaxy halo, galaxy-group, and LSS parameters blindly from P(lambda_rnd).

    Fits the observed 1-point histogram ``P(lambda_rnd)`` by Multinomial MLE using the
    zero-parameter ``SingleGalaxyJumpDistribution`` and locked correlated-structure
    variance ``sigma_lss^2`` from disjoint aperture pairs (or ``sigma_lss_sq_override``).

    Args:
        sample: Blind ``RandomSkySightlineSample`` measured at fixed threshold ``lambda_cut``.
        jump_dist: Precomputed blind ``SingleGalaxyJumpDistribution`` for the same threshold.
        config: Optional ``RandomSkyCalibrationConfig`` (defaults to cosmology-dependent NL).
        sigma_lss_sq_override: Optional precomputed ``sigma_lss^2`` when ``sample.lambda_rnd_pair``
            is omitted.

    Returns:
        A ``RandomSkyCalibrationResult`` with locked physical variance components,
        galaxy-group third central moment, PDF diagnostics, and cosmology provenance.

    Raises:
        ValueError: If neither ``sample.lambda_rnd_pair`` nor ``sigma_lss_sq_override``
            is provided.
    """
    cfg = RandomSkyCalibrationConfig() if config is None else config
    det = detrend_random_richness_vs_redshift(
        sample.z_rnd,
        sample.lambda_rnd,
        lambda_rnd_pair=sample.lambda_rnd_pair,
        poly_deg=cfg.detrend_poly_deg,
    )
    lam_mean = float(np.mean(sample.lambda_rnd))
    var_within_z = float(np.var(det.residuals))
    var_pooled = float(np.var(sample.lambda_rnd))

    if sigma_lss_sq_override is not None:
        if sigma_lss_sq_override < 0.0:
            raise ValueError(f"sigma_lss_sq_override must be non-negative, got {sigma_lss_sq_override}")
        sigma_lss_sq = float(sigma_lss_sq_override)
        var_lss = sigma_lss_sq * (lam_mean * lam_mean)
        alpha_lss = 1.0
        b_bar_lambda: float | None = None
        extrap_mode = cfg.lss.mode
        cosmology_note = "explicit sigma_lss_sq_override (no disjoint-pair extrapolation)"
    else:
        lss_res = extrapolate_disjoint_pair_lss_variance(
            sample,
            cfg.lss,
            detrend_poly_deg=cfg.detrend_poly_deg,
        )
        sigma_lss_sq = lss_res.sigma_lss_sq
        var_lss = lss_res.var_lss
        alpha_lss = lss_res.alpha_lss
        b_bar_lambda = lss_res.b_bar_lambda
        extrap_mode = lss_res.mode
        cosmology_note = lss_res.cosmology_note

    hist_edges = _get_hist_edges()
    counts, _ = np.histogram(sample.lambda_rnd, bins=hist_edges)
    psi_1g_unit = single_galaxy_characteristic_exponent(jump_dist, 1.0, cfg.n_fft)
    x_grid = np.arange(cfg.n_fft, dtype=np.float64) * jump_dist.dw

    z_lams: FloatArray | None = None
    if cfg.use_z_mixing:
        gl5_x, _ = _get_gl5_nodes()
        z_nodes = 0.5 * (sample.z_max - sample.z_min) * gl5_x + 0.5 * (sample.z_min + sample.z_max)
        cand_lams = np.maximum(np.polyval(det.poly_coeffs, z_nodes - det.z_pivot), 0.05)
        if float(np.ptp(cand_lams)) > 1e-3 * max(lam_mean, 1e-6):
            z_lams = np.asarray(cand_lams, dtype=np.float64)

    f_lo, f_hi = cfg.f_1g_bounds
    a_lo, a_hi = cfg.alpha_grp_bounds
    w_lo, w_hi = cfg.w_star_grp_bounds
    ln_w_lo, ln_w_hi = math.log(w_lo), math.log(w_hi)

    best_res: Any = None
    if cfg.lock_variance:
        s2_mean = float(np.mean(sample.sum_w2)) if sample.sum_w2 is not None else None
        v_pair = max(var_within_z - s2_mean - var_lss, 0.05) if s2_mean is not None else None

        def _target_w_eff_grp(f1g: float) -> float:
            lam_grp = max((1.0 - f1g) * lam_mean, 1e-6)
            if v_pair is not None and s2_mean is not None:
                v_grp_t = v_pair + (1.0 - f1g) * s2_mean
            else:
                v_grp_t = max(var_within_z - f1g * lam_mean * jump_dist.w_eff_1g - var_lss, 0.05)
            return max(v_grp_t / lam_grp, 0.10)

        def _neg_ll_2p(theta: FloatArray) -> float:
            f1g, a_grp = float(theta[0]), float(theta[1])
            if not (f_lo <= f1g <= f_hi and a_lo <= a_grp <= a_hi):
                return 1e12
            w_star, _, _, _ = _solve_w_star_for_group_variance(
                x_grid,
                a_grp,
                _target_w_eff_grp(f1g),
                w_min_grp=cfg.w_min_grp,
                w_max_grp=cfg.w_max_grp,
            )
            ev = evaluate_cox_levy_lognormal_pdf(
                jump_dist,
                lam_mean,
                f1g,
                a_grp,
                w_star,
                sigma_lss_sq,
                n_fft=cfg.n_fft,
                w_min_grp=cfg.w_min_grp,
                w_max_grp=cfg.w_max_grp,
                lambda_rnd_z_nodes=z_lams,
                _psi_1g_unit_fft=psi_1g_unit,
            )
            hist_p = _bin_pmf_to_hist(ev.x_grid, ev.pmf, hist_edges)
            return -float(np.sum(counts * np.log(hist_p)))

        for x0 in (
            np.array([np.clip(0.70, f_lo + 0.02, f_hi - 0.02), np.clip(-0.15, a_lo + 0.05, a_hi - 0.05)]),
            np.array([np.clip(0.55, f_lo + 0.02, f_hi - 0.02), np.clip(0.40, a_lo + 0.05, a_hi - 0.05)]),
        ):
            res = minimize(
                _neg_ll_2p,
                x0,
                method="Nelder-Mead",
                options={"xatol": 2e-3, "fatol": 5e-3, "maxiter": cfg.maxiter},
            )
            if best_res is None or float(res.fun) < float(best_res.fun):
                best_res = res

        f_hat = float(best_res.x[0])
        a_hat = float(best_res.x[1])
        w_star_hat, _, _, _ = _solve_w_star_for_group_variance(
            x_grid,
            a_hat,
            _target_w_eff_grp(f_hat),
            w_min_grp=cfg.w_min_grp,
            w_max_grp=cfg.w_max_grp,
        )
    else:
        def _neg_ll_3p(theta: FloatArray) -> float:
            f1g, a_grp, ln_ws = float(theta[0]), float(theta[1]), float(theta[2])
            if not (f_lo <= f1g <= f_hi and a_lo <= a_grp <= a_hi and ln_w_lo <= ln_ws <= ln_w_hi):
                return 1e12
            ev = evaluate_cox_levy_lognormal_pdf(
                jump_dist,
                lam_mean,
                f1g,
                a_grp,
                math.exp(ln_ws),
                sigma_lss_sq,
                n_fft=cfg.n_fft,
                w_min_grp=cfg.w_min_grp,
                w_max_grp=cfg.w_max_grp,
                lambda_rnd_z_nodes=z_lams,
                _psi_1g_unit_fft=psi_1g_unit,
            )
            hist_p = _bin_pmf_to_hist(ev.x_grid, ev.pmf, hist_edges)
            return -float(np.sum(counts * np.log(hist_p)))

        for x0 in (
            np.array(
                [
                    np.clip(0.72, f_lo + 0.02, f_hi - 0.02),
                    np.clip(-0.15, a_lo + 0.05, a_hi - 0.05),
                    math.log(np.clip(4.0, w_lo * 1.1, w_hi * 0.9)),
                ]
            ),
            np.array(
                [
                    np.clip(0.55, f_lo + 0.02, f_hi - 0.02),
                    np.clip(0.40, a_lo + 0.05, a_hi - 0.05),
                    math.log(np.clip(2.2, w_lo * 1.1, w_hi * 0.9)),
                ]
            ),
        ):
            res = minimize(
                _neg_ll_3p,
                x0,
                method="Nelder-Mead",
                options={"xatol": 2e-3, "fatol": 5e-3, "maxiter": cfg.maxiter},
            )
            if best_res is None or float(res.fun) < float(best_res.fun):
                best_res = res

        f_hat = float(best_res.x[0])
        a_hat = float(best_res.x[1])
        w_star_hat = float(math.exp(float(best_res.x[2])))

    ev_hat = evaluate_cox_levy_lognormal_pdf(
        jump_dist,
        lam_mean,
        f_hat,
        a_hat,
        w_star_hat,
        sigma_lss_sq,
        n_fft=cfg.n_fft,
        w_min_grp=cfg.w_min_grp,
        w_max_grp=cfg.w_max_grp,
        lambda_rnd_z_nodes=z_lams,
        _psi_1g_unit_fft=psi_1g_unit,
    )
    ks_stat, p15_mod, p15_obs = _compute_pdf_diagnostics(
        sample.lambda_rnd, ev_hat.x_grid, ev_hat.pmf, jump_dist.dw
    )

    return RandomSkyCalibrationResult(
        lambda_rnd=lam_mean,
        var_total=var_within_z,
        var_1g=ev_hat.var_1g,
        var_grp=ev_hat.var_grp,
        var_lss=var_lss,
        mu3_grp=ev_hat.mu3_grp,
        sigma_lss_sq=sigma_lss_sq,
        b_bar_lambda=b_bar_lambda,
        f_1g=f_hat,
        alpha_grp=a_hat,
        w_star_grp=w_star_hat,
        ks_stat=ks_stat,
        tail_prob_ge15_model=p15_mod,
        tail_prob_ge15_obs=p15_obs,
        extrapolation_mode=extrap_mode,
        cosmology_note=cosmology_note,
        x_grid=ev_hat.x_grid,
        pmf_model=ev_hat.pmf,
        neg_log_likelihood=float(best_res.fun),
        alpha_lss=alpha_lss,
        var_pooled=var_pooled,
        p_1g_grid=jump_dist.w_grid.copy(),
        p_1g_weights=jump_dist.p_1g_pmf.copy(),
        w_min_grp=float(cfg.w_min_grp),
        w_max_grp=cfg.w_max_grp,
    )
