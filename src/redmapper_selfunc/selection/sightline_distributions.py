"""Swappable sightline richness distributions P(lambda_2h) via Pydantic discriminated union.

Provides four physically grounded conditional sightline richness distribution families
behind a single strictly blind Layer 3 interface:

1. ``cox_levy_lognormal``: Paper I default Cox-Levy model combining a discrete
   single-galaxy jump PMF ``p_1g(w)``, a unified tempered-stable / tempered-Gamma
   galaxy-group jump measure ``nu_grp(dw) ~ w^(alpha_grp - 1) exp(-w / w_star_grp) dw``
   on ``alpha_grp in (-0.75, 4.0]`` (with optional lower/upper truncation
   ``w_min_grp``, ``w_max_grp``), and Log-Normal large-scale structure variance
   ``sigma_lss_sq``, evaluated via 1D FFT (``irfft``) and Gauss-Hermite quadrature.
2. ``compound_negative_binomial``: First-principles counts-in-cells model combining
   ``p_1g(w)`` with a galaxy-group weight kernel (``tempered_gamma`` under Bayesian
   deblending or ``schechter_beta`` for raw projection) and Negative Binomial halo
   count clustering ``xi_hh_ww``, inverted deterministically via 1D FFT.
3. ``offset_lognormal``: Truncated offset log-normal in ``ln(lambda_2h + b_0)`` on
   ``lambda_2h >= 0``, supporting direct empirical parameters or the zero-fit
   cumulant bridge ``offset_lognormal_from_cumulants``.
4. ``emg_or_exponential``: Literature benchmark family supporting both Costanzi-style
   zero-inflated / tail-calibrated exponentials and Grandis-style Exponentially
   Modified Gaussian (EMG) distributions.
"""

from __future__ import annotations

import functools
import math
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, TypeAdapter, model_validator
from pydantic.dataclasses import dataclass
from scipy.optimize import brentq
from scipy.special import beta as scipy_beta
from scipy.special import erfcx, gammainc, log_ndtr, ndtr

from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

SightlineKernelType = Literal[
    "cox_levy_lognormal",
    "compound_negative_binomial",
    "offset_lognormal",
    "emg_or_exponential",
]

_CONFIG_STRICT = ConfigDict(extra="forbid", validate_assignment=True)
_RESULT_STRICT = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
_HALF_LOG2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_MAX_FFT_SIZE = 1 << 18


@functools.lru_cache(maxsize=8)
def _gauss_hermite_nodes(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Return standard-normal Gauss-Hermite nodes ``z_q`` and probabilities ``p_q``."""
    x_q, w_q = np.polynomial.hermite.hermgauss(n_nodes)
    z_q = np.asarray(_SQRT2 * x_q, dtype=np.float64)
    p_q = np.asarray(w_q / math.sqrt(math.pi), dtype=np.float64)
    return z_q, p_q


@functools.lru_cache(maxsize=8)
def _gauss_legendre_01(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Return Gauss-Legendre nodes and weights mapped onto ``[0, 1]``."""
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)
    t_01 = np.asarray(0.5 * (x_gl + 1.0), dtype=np.float64)
    w_01 = np.asarray(0.5 * w_gl, dtype=np.float64)
    return t_01, w_01


def _validate_p1g_pair(
    p_1g_grid: list[float] | None,
    p_1g_weights: list[float] | None,
) -> None:
    """Validate an optional ``(p_1g_grid, p_1g_weights)`` discrete jump PMF pair."""
    if (p_1g_grid is None) != (p_1g_weights is None):
        raise ValueError("p_1g_grid and p_1g_weights must either both be provided or both be None")
    if p_1g_grid is None or p_1g_weights is None:
        return
    if len(p_1g_grid) == 0 or len(p_1g_grid) != len(p_1g_weights):
        raise ValueError("p_1g_grid and p_1g_weights must be non-empty sequences of equal length")
    w_arr = np.asarray(p_1g_grid, dtype=np.float64)
    p_arr = np.asarray(p_1g_weights, dtype=np.float64)
    if not (np.all(np.isfinite(w_arr)) and np.all(np.isfinite(p_arr))):
        raise ValueError("p_1g_grid and p_1g_weights must contain only finite values")
    if np.any(w_arr < 0.0):
        raise ValueError("p_1g_grid entries must be non-negative")
    if np.any(p_arr < 0.0):
        raise ValueError("p_1g_weights entries must be non-negative")
    pos_mass = float(np.sum(p_arr[w_arr > 0.0]))
    if pos_mass <= 0.0:
        raise ValueError("p_1g_weights must place positive probability mass on w > 0")


def discrete_tempered_group_jump_weights(
    dx: float,
    n_fft: int,
    alpha_grp: float,
    w_star_grp: float,
    *,
    w_min_grp: float | None = None,
    w_max_grp: float | None = None,
) -> FloatArray:
    """Build cell-integrated discrete galaxy-group Levy weights normalized to unit richness.

    Follows the canonical Step 1 Levy jump-measure convention
    ``nu_grp(dw) ~ w^(alpha_grp - 1) exp(-w / w_star_grp) dw`` on
    ``alpha_grp in (-0.75, 4.0]``:

    - ``alpha_grp > 0``: tempered Gamma jump kernel integrated analytically with
      ``scipy.special.gammainc`` across each cell (using the exact matching richness-mass
      integral on any cell touching ``w = 0`` for smooth continuity across ``alpha_grp = 0``).
    - ``-0.75 < alpha_grp <= 0``: tempered stable jump kernel (stability index
      ``-alpha_grp``) integrated across each cell via 8-node Gauss-Legendre quadrature
      (using the analytic power-law substitution on any cell touching ``w = 0``).

    When untruncated, the continuous effective group weight satisfies
    ``w_eff,grp = (alpha_grp + 1) * w_star_grp`` across both regimes. Optional lower
    (``w_min_grp``) and upper (``w_max_grp``, e.g. ``w <= lambda_h`` under richest-first
    percolation) cutoffs truncate the measure strictly to ``[w_min_grp, w_max_grp]``.

    Args:
        dx: Uniform FFT grid spacing ``Delta lambda > 0``.
        n_fft: Full 1D FFT grid length (integer ``>= 4``).
        alpha_grp: Canonical Levy power-law index in ``(-0.75, 4.0]``.
        w_star_grp: Exponential tempering scale ``w_{*,grp} > 0``.
        w_min_grp: Optional lower truncation weight ``>= 0``.
        w_max_grp: Optional upper truncation weight ``> 0`` (must exceed ``w_min_grp``).

    Returns:
        Array ``nu_unit`` of shape ``(n_fft,)`` with ``nu_unit[0] == 0.0``,
        ``nu_unit >= 0.0``, and ``sum_k (k * dx) * nu_unit[k] == 1.0``.

    Raises:
        ValueError: If arguments violate domain bounds or yield zero active mass.
    """
    if not (math.isfinite(dx) and dx > 0.0):
        raise ValueError(f"dx must be finite and positive, got {dx}")
    if n_fft < 4:
        raise ValueError(f"n_fft must be >= 4, got {n_fft}")
    if not (math.isfinite(alpha_grp) and -0.75 < alpha_grp <= 4.0):
        raise ValueError(f"alpha_grp must lie in (-0.75, 4.0], got {alpha_grp}")
    if not (math.isfinite(w_star_grp) and w_star_grp > 0.0):
        raise ValueError(f"w_star_grp must be finite and positive, got {w_star_grp}")

    lo_bound = 0.0 if w_min_grp is None else float(w_min_grp)
    if not (math.isfinite(lo_bound) and lo_bound >= 0.0):
        raise ValueError(f"w_min_grp must be finite and non-negative, got {w_min_grp}")

    grid_hi = (float(n_fft) - 0.5) * dx
    if w_max_grp is not None:
        if not (math.isfinite(w_max_grp) and w_max_grp > 0.0):
            raise ValueError(f"w_max_grp must be finite and positive, got {w_max_grp}")
        if w_max_grp <= lo_bound:
            raise ValueError(f"w_max_grp ({w_max_grp}) must exceed w_min_grp ({lo_bound})")
        hi_bound = min(float(w_max_grp), grid_hi)
    else:
        hi_bound = grid_hi

    if hi_bound <= lo_bound:
        raise ValueError(f"Empty truncation interval [{lo_bound}, {hi_bound}] on FFT grid")

    xk = np.arange(1, n_fft, dtype=np.float64) * dx
    edges_hi = (np.arange(1, n_fft, dtype=np.float64) + 0.5) * dx
    edges_lo = np.empty_like(edges_hi)
    edges_lo[0] = 0.0
    edges_lo[1:] = edges_hi[:-1]

    cell_lo = np.maximum(edges_lo, lo_bound)
    cell_hi = np.minimum(edges_hi, hi_bound)
    active = cell_hi > cell_lo
    if not np.any(active):
        raise ValueError(
            f"No active FFT cells inside [{lo_bound}, {hi_bound}] with dx={dx}, n_fft={n_fft}"
        )

    nu_raw = np.zeros(n_fft - 1, dtype=np.float64)
    pos = active & (cell_lo > 0.0)
    zero = active & (cell_lo <= 0.0)

    if alpha_grp > 0.0:
        if np.any(pos):
            nu_raw[pos] = np.maximum(
                gammainc(alpha_grp, cell_hi[pos] / w_star_grp)
                - gammainc(alpha_grp, cell_lo[pos] / w_star_grp),
                0.0,
            )
        if np.any(zero):
            # Exact matching scale with gammainc(alpha_grp):
            # int_0^hi w^alpha exp(-w/w*) dw / (Gamma(alpha) w*^alpha) = alpha * w* * gammainc(alpha+1, hi/w*)
            nu_raw[zero] = (
                alpha_grp * w_star_grp * gammainc(alpha_grp + 1.0, cell_hi[zero] / w_star_grp)
            ) / xk[zero]
    else:
        u_01, w_01 = _gauss_legendre_01(8)
        if np.any(pos):
            lo_p = cell_lo[pos, None]
            hi_p = cell_hi[pos, None]
            w_q = lo_p + (hi_p - lo_p) * u_01[None, :]
            nu_raw[pos] = (hi_p[:, 0] - lo_p[:, 0]) * np.sum(
                w_01[None, :] * np.power(w_q, alpha_grp - 1.0) * np.exp(-w_q / w_star_grp),
                axis=1,
            )
        if np.any(zero):
            ap1 = alpha_grp + 1.0
            hi_z = cell_hi[zero, None]
            w_z = hi_z * np.power(u_01[None, :], 1.0 / ap1)
            m_z = (np.power(hi_z[:, 0], ap1) / ap1) * np.sum(
                w_01[None, :] * np.exp(-w_z / w_star_grp),
                axis=1,
            )
            nu_raw[zero] = m_z / xk[zero]

    richness_norm = float(np.sum(xk * nu_raw))
    if not (math.isfinite(richness_norm) and richness_norm > 0.0):
        raise ValueError(
            f"Galaxy-group jump measure normalization collapsed (alpha_grp={alpha_grp}, "
            f"w_star_grp={w_star_grp}, w_min_grp={w_min_grp}, w_max_grp={w_max_grp})"
        )

    nu_unit = np.zeros(n_fft, dtype=np.float64)
    nu_unit[1:] = nu_raw / richness_norm
    return nu_unit


@dataclass(config=_CONFIG_STRICT)
class CoxLevyLogNormalKernelConfig:
    """Configuration for the Paper I Cox-Levy + Log-Normal LSS sightline distribution.

    Uses the canonical Step 1 Levy jump-measure convention
    ``nu_grp(dw) ~ w^(alpha_grp - 1) exp(-w / w_star_grp) dw`` on
    ``alpha_grp in (-0.75, 4.0]``: ``-0.75 < alpha_grp <= 0`` is tempered stable
    (stability index ``-alpha_grp``) and ``alpha_grp > 0`` is tempered Gamma
    (shape ``alpha_grp``), with untruncated effective weight
    ``w_eff,grp = (alpha_grp + 1) * w_star_grp``.

    Attributes:
        kernel_type: Discriminator tag (``"cox_levy_lognormal"``).
        f_1g: Fraction of mean sightline richness ``mu_2h`` carried by single-galaxy halos.
        alpha_grp: Canonical Levy power-law index in ``(-0.75, 4.0]`` (``<= 0`` tempered
            stable; ``> 0`` tempered Gamma).
        w_star_grp: Exponential tempering scale ``w_{*,grp}`` of galaxy-group jumps.
        sigma_lss_sq: Log-Normal large-scale structure variance ``sigma_lss^2``.
        group_kernel_type: Optional regime assertion (``"auto"`` infers from the sign of
            ``alpha_grp``; ``"tempered_stable"`` enforces ``alpha_grp <= 0``;
            ``"tempered_gamma"`` enforces ``alpha_grp > 0``).
        p_1g_grid: Optional discrete jump-weight grid for single-galaxy halos ``p_1g(w)``.
        p_1g_weights: Optional discrete probabilities matching ``p_1g_grid``.
        n_gh_nodes: Number of Gauss-Hermite quadrature nodes for Log-Normal LSS integration.
        w_min_grp: Optional lower weight truncation ``w_min_grp >= 0`` on ``nu_grp``.
        w_max_grp: Optional upper rank truncation ``w_max_grp > 0`` on ``nu_grp`` (e.g.
            ``w <= lambda_h`` in richest-first percolation mode).
    """

    kernel_type: Literal["cox_levy_lognormal"] = "cox_levy_lognormal"
    f_1g: float = Field(default=0.75, ge=0.0, le=1.0)
    alpha_grp: float = Field(default=-0.50, gt=-0.75, le=4.0)
    w_star_grp: float = Field(default=4.0, gt=0.0)
    sigma_lss_sq: float = Field(default=0.10, ge=0.0)
    group_kernel_type: Literal["auto", "tempered_stable", "tempered_gamma"] = "auto"
    p_1g_grid: list[float] | None = None
    p_1g_weights: list[float] | None = None
    n_gh_nodes: int = Field(default=32, ge=8, le=128)
    w_min_grp: float | None = Field(default=None, ge=0.0)
    w_max_grp: float | None = Field(default=None, gt=0.0)

    @property
    def resolved_group_regime(self) -> Literal["tempered_stable", "tempered_gamma"]:
        """Return active galaxy-group regime inferred from the canonical sign of ``alpha_grp``."""
        return "tempered_stable" if self.alpha_grp <= 0.0 else "tempered_gamma"

    @model_validator(mode="after")
    def _validate_parameters(self) -> CoxLevyLogNormalKernelConfig:
        if self.group_kernel_type == "tempered_stable" and self.alpha_grp > 0.0:
            raise ValueError(
                f"Canonical tempered_stable regime requires -0.75 < alpha_grp <= 0.0, "
                f"got alpha_grp={self.alpha_grp}"
            )
        if self.group_kernel_type == "tempered_gamma" and self.alpha_grp <= 0.0:
            raise ValueError(
                f"Canonical tempered_gamma regime requires 0.0 < alpha_grp <= 4.0, "
                f"got alpha_grp={self.alpha_grp}"
            )
        if (
            self.w_max_grp is not None
            and self.w_min_grp is not None
            and self.w_max_grp <= self.w_min_grp
        ):
            raise ValueError(
                f"w_max_grp ({self.w_max_grp}) must exceed w_min_grp ({self.w_min_grp})"
            )
        _validate_p1g_pair(self.p_1g_grid, self.p_1g_weights)
        return self


@dataclass(config=_CONFIG_STRICT)
class CompoundNegativeBinomialKernelConfig:
    """Configuration for the first-principles Compound Negative Binomial sightline kernel.

    Attributes:
        kernel_type: Discriminator tag (``"compound_negative_binomial"``).
        f_1g: Single-galaxy halo count fraction ``Nbar_2h,1g / Nbar_2h`` in the mixture PMF.
        group_kernel_type: Galaxy-group jump kernel (``"tempered_gamma"`` or ``"schechter_beta"``).
        xi_hh_ww: Double-window halo count auto-correlation ``xi_hh^{WW}`` (0 gives Compound Poisson).
        a_w: Low-weight Gamma shape ``a_w`` used when ``group_kernel_type == "tempered_gamma"``.
        w_star: Exponential cutoff scale ``w_*`` used when ``group_kernel_type == "tempered_gamma"``.
        alpha_sch: Schechter faint-end slope used when ``group_kernel_type == "schechter_beta"``.
        lambda_star_grp: Schechter cutoff richness used when ``group_kernel_type == "schechter_beta"``.
        lambda_min_grp: Lower intrinsic richness bound used when ``group_kernel_type == "schechter_beta"``.
        a_ap: Lower Beta transmission shape used when ``group_kernel_type == "schechter_beta"``.
        b_ap: Upper Beta transmission shape used when ``group_kernel_type == "schechter_beta"``.
        w_min: Lower weight floor ``w_min`` for galaxy-group jumps.
        p_1g_grid: Optional discrete jump-weight grid for single-galaxy halos ``p_1g(w)``.
        p_1g_weights: Optional discrete probabilities matching ``p_1g_grid``.
    """

    kernel_type: Literal["compound_negative_binomial"] = "compound_negative_binomial"
    f_1g: float = Field(default=0.88, ge=0.0, le=1.0)
    group_kernel_type: Literal["tempered_gamma", "schechter_beta"] = "tempered_gamma"
    xi_hh_ww: float = Field(default=0.095, ge=0.0)
    a_w: float = Field(default=0.415, gt=0.0)
    w_star: float = Field(default=1.45, gt=0.0)
    alpha_sch: float = Field(default=-1.60, gt=-3.5, lt=2.0)
    lambda_star_grp: float = Field(default=11.7, gt=0.0)
    lambda_min_grp: float = Field(default=1.44, gt=0.0)
    a_ap: float = Field(default=0.318, gt=0.0)
    b_ap: float = Field(default=1.155, gt=0.0)
    w_min: float = Field(default=0.01, ge=0.0)
    p_1g_grid: list[float] | None = None
    p_1g_weights: list[float] | None = None

    @model_validator(mode="after")
    def _validate_parameters(self) -> CompoundNegativeBinomialKernelConfig:
        _validate_p1g_pair(self.p_1g_grid, self.p_1g_weights)
        return self


@dataclass(config=_CONFIG_STRICT)
class OffsetLogNormalKernelConfig:
    """Configuration for the truncated offset log-normal sightline kernel on ``lambda_2h >= 0``.

    Attributes:
        kernel_type: Discriminator tag (``"offset_lognormal"``).
        b_0: Positive additive richness offset ``b_0`` in ``ln(lambda_2h + b_0)``.
        sigma_ln: Log-normal standard deviation ``sigma_ln`` of ``ln(lambda_2h + b_0)``.
        mu_0: Optional explicit log-mean ``mu_0``. When ``None``, ``mu_0`` is solved by
            exact truncated-mean Newton inversion so ``E[lambda_2h | lambda_2h >= 0] == mu_2h``.
    """

    kernel_type: Literal["offset_lognormal"] = "offset_lognormal"
    b_0: float = Field(default=3.0, gt=0.0)
    sigma_ln: float = Field(default=0.35, gt=0.0, le=3.0)
    mu_0: float | None = None


@dataclass(config=_CONFIG_STRICT)
class EmgOrExponentialKernelConfig:
    """Configuration for Costanzi-style exponential or Grandis-style EMG benchmark kernels.

    Attributes:
        kernel_type: Discriminator tag (``"emg_or_exponential"``).
        variant: Benchmark family (``"zero_inflated_exponential"`` or ``"emg"``).
        f_zero: Point-mass fraction ``f_0`` at ``lambda_2h = 0`` for ``zero_inflated_exponential``.
        tau: Optional exponential decay rate ``tau``. When ``None``, solved from ``mu_2h``
            (using ``lambda_0`` and ``f_zero`` for exponential, or ``emg_exp_fraction`` for EMG).
        lambda_0: Optional exponential onset ``lambda_0 >= 0`` for ``zero_inflated_exponential``.
        sigma_gauss: Gaussian core standard deviation ``sigma_g`` for ``emg``.
        emg_exp_fraction: Fraction of ``mu_2h`` carried by the exponential scale ``1 / tau`` when
            ``variant == "emg"`` and ``tau is None``.
        truncate_zero: If ``True``, restrict ``emg`` to ``lambda_2h >= 0`` and invert ``mu_g`` so
            the truncated mean equals ``mu_2h`` exactly.
    """

    kernel_type: Literal["emg_or_exponential"] = "emg_or_exponential"
    variant: Literal["zero_inflated_exponential", "emg"] = "zero_inflated_exponential"
    f_zero: float = Field(default=0.0, ge=0.0, lt=1.0)
    tau: float | None = Field(default=None, gt=0.0)
    lambda_0: float | None = Field(default=None, ge=0.0)
    sigma_gauss: float = Field(default=0.8, gt=0.0)
    emg_exp_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    truncate_zero: bool = True


SightlineDistributionConfig = Annotated[
    CoxLevyLogNormalKernelConfig
    | CompoundNegativeBinomialKernelConfig
    | OffsetLogNormalKernelConfig
    | EmgOrExponentialKernelConfig,
    Field(discriminator="kernel_type"),
]


@functools.lru_cache(maxsize=1)
def _config_type_adapter() -> TypeAdapter[SightlineDistributionConfig]:
    """Lazily build and cache the Pydantic TypeAdapter for the discriminated union."""
    return TypeAdapter(SightlineDistributionConfig)


def parse_sightline_distribution_config(
    data: SightlineDistributionConfig | dict[str, Any] | str,
) -> SightlineDistributionConfig:
    """Deserialize and strictly validate any sightline distribution config from dict or JSON.

    Args:
        data: Already-validated config model, plain dictionary, or JSON string with
            a ``kernel_type`` discriminator field.

    Returns:
        Validated concrete configuration model in ``SightlineDistributionConfig``.

    Raises:
        pydantic.ValidationError: If ``kernel_type`` is invalid, parameters are out of
            bounds, or unexpected/extra keys are present.
    """
    if isinstance(
        data,
        (
            CoxLevyLogNormalKernelConfig,
            CompoundNegativeBinomialKernelConfig,
            OffsetLogNormalKernelConfig,
            EmgOrExponentialKernelConfig,
        ),
    ):
        return data
    adapter = _config_type_adapter()
    if isinstance(data, str):
        return adapter.validate_json(data)
    return adapter.validate_python(data)


def offset_lognormal_from_cumulants(
    mu_2h: float,
    w_eff_hod_vsq_over_v: float,
    sigma_lss_sq: float,
    *,
    match_exact_variance: bool = False,
) -> OffsetLogNormalKernelConfig:
    """Construct an ``OffsetLogNormalKernelConfig`` via the zero-fit cumulant bridge.

    Implements the analytical bridge mapping Compound Negative Binomial / Cox-Levy
    cumulants ``(mu_2h, w_hod^eff V_lambda^sq / V_lambda, sigma_lss^2)`` onto the
    additive richness offset and log-normal width:

    ``b_0^pred = (w_hod^eff V_lambda^sq / V_lambda) / (2 sigma_lss^2)``,
    ``sigma_0^pred = sqrt(ln(1 + sigma_lss^2))``.

    When ``match_exact_variance`` is ``True``, adjusts ``sigma_ln`` using the exact
    untruncated second-moment relation
    ``sigma_ln = sqrt(ln(1 + Var_target / (mu_2h + b_0^pred)^2))`` where
    ``Var_target = (w_hod^eff V_lambda^sq / V_lambda) * mu_2h + sigma_lss^2 * mu_2h^2``.

    Args:
        mu_2h: Mean sightline richness ``mu_2h > 0``.
        w_eff_hod_vsq_over_v: Halo-multiplicity dispersion term
            ``w_hod^eff * V_lambda^sq / V_lambda > 0``.
        sigma_lss_sq: Large-scale structure variance ``sigma_lss^2 > 0`` (or ``xi_hh^{WW}``).
        match_exact_variance: If ``True``, adjust ``sigma_ln`` to match the exact quadratic
            target variance at finite ``mu_2h``; if ``False`` (default), use the exact
            zero-fit formula ``sigma_0^pred = sqrt(ln(1 + sigma_lss^2))``.

    Returns:
        Validated ``OffsetLogNormalKernelConfig`` with ``mu_0=None`` so
        ``evaluate_sightline_distribution`` recovers ``mean == mu_2h`` exactly.

    Raises:
        ValueError: If any input cumulant is non-positive or non-finite.
    """
    if not (math.isfinite(mu_2h) and mu_2h > 0.0):
        raise ValueError(f"mu_2h must be finite and positive, got {mu_2h}")
    if not (math.isfinite(w_eff_hod_vsq_over_v) and w_eff_hod_vsq_over_v > 0.0):
        raise ValueError(
            f"w_eff_hod_vsq_over_v must be finite and positive, got {w_eff_hod_vsq_over_v}"
        )
    if not (math.isfinite(sigma_lss_sq) and sigma_lss_sq > 0.0):
        raise ValueError(f"sigma_lss_sq must be finite and positive, got {sigma_lss_sq}")

    b_0_pred = w_eff_hod_vsq_over_v / (2.0 * sigma_lss_sq)
    if match_exact_variance:
        var_target = w_eff_hod_vsq_over_v * mu_2h + sigma_lss_sq * (mu_2h**2)
        sigma_ln = math.sqrt(math.log1p(var_target / ((mu_2h + b_0_pred) ** 2)))
    else:
        sigma_ln = math.sqrt(math.log1p(sigma_lss_sq))
    return OffsetLogNormalKernelConfig(b_0=b_0_pred, sigma_ln=sigma_ln, mu_0=None)


@dataclass(config=_RESULT_STRICT)
class SightlineDistributionResult:
    """Evaluated sightline richness distribution ``P(lambda_2h)`` and exact moments.

    Attributes:
        grid_lambda: Uniform non-negative richness evaluation grid starting at 0.
        pdf: Continuous probability density ``P(lambda_2h)`` evaluated on ``grid_lambda``.
        cdf: Cumulative distribution function ``P(lambda_2h <= x)`` on ``grid_lambda``.
        upper_tail: Upper-tail exceedance probability ``P(lambda_2h >= x)`` on ``grid_lambda``.
        mean: Exact analytical mean ``E[lambda_2h]``.
        variance: Exact analytical variance ``Var(lambda_2h)``.
        dispersion_D_lambda: Sightline richness dispersion ``D_lambda = Var(lambda_2h) / mean``.
        third_central_moment: Exact analytical third central moment ``E[(lambda_2h - mean)^3]``.
        kernel_type: Discriminator name of the evaluated sightline kernel family.
        zero_atom_mass: Discrete probability mass at ``lambda_2h = 0`` (e.g. clean-sightline
            fraction ``f_0`` for zero-inflated exponential or ``P(k = 0)`` for compound kernels).
    """

    grid_lambda: FloatArray
    pdf: FloatArray
    cdf: FloatArray
    upper_tail: FloatArray
    mean: float
    variance: float
    dispersion_D_lambda: float
    third_central_moment: float
    kernel_type: SightlineKernelType
    zero_atom_mass: float = 0.0

    def exceedance_at(self, x: FloatArray | float) -> FloatArray:
        """Vectorized linear interpolation of upper-tail exceedance ``P(lambda_2h >= x)``.

        Args:
            x: Richness threshold(s) at which to evaluate ``P(lambda_2h >= x)``.

        Returns:
            Interpolated upper-tail probabilities bounded in ``[0, 1]`` (1 for ``x <= 0``,
            0 above the grid ceiling).
        """
        x_arr = np.asarray(x, dtype=np.float64)
        vals = np.interp(x_arr, self.grid_lambda, self.upper_tail, left=1.0, right=0.0)
        return np.asarray(np.clip(vals, 0.0, 1.0), dtype=np.float64)

    def pdf_at(self, x: FloatArray | float) -> FloatArray:
        """Vectorized linear interpolation of probability density ``P(lambda_2h = x)``.

        Args:
            x: Richness value(s) at which to evaluate the density.

        Returns:
            Non-negative interpolated density values (0 outside the grid support).
        """
        x_arr = np.asarray(x, dtype=np.float64)
        vals = np.interp(x_arr, self.grid_lambda, self.pdf, left=0.0, right=0.0)
        return np.asarray(np.maximum(vals, 0.0), dtype=np.float64)


def _next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= max(n, 2048)``."""
    target = max(int(n), 2048)
    p = 1 << (target - 1).bit_length()
    return min(p, _MAX_FFT_SIZE)


def _deposit_p1g_on_fft_grid(
    n_fft: int,
    d_lambda: float,
    p_1g_grid: list[float] | None,
    p_1g_weights: list[float] | None,
) -> FloatArray:
    """Deposit single-galaxy jump PMF ``p_1g(w)`` conservatively onto ``j * d_lambda`` (``j >= 1``).

    Preserves exact total mass (= 1) and exact first moment ``E[w]`` via linear cell
    splitting while enforcing ``pmf[0] = 0``.
    """
    if p_1g_grid is None or p_1g_weights is None:
        n_def = max(int(round(0.95 / d_lambda)), 10)
        w_src = np.linspace(d_lambda, 0.95, n_def, dtype=np.float64)
        p_src = (w_src ** (-0.4)) * ((1.0 - w_src) ** 1.2)
    else:
        w_src = np.asarray(p_1g_grid, dtype=np.float64)
        p_src = np.asarray(p_1g_weights, dtype=np.float64)
        keep = (w_src > 0.0) & (p_src > 0.0)
        w_src = w_src[keep]
        p_src = p_src[keep]

    p_src = p_src / float(np.sum(p_src))
    pmf = np.zeros(n_fft, dtype=np.float64)
    pos = w_src / d_lambda
    idx_lo = np.floor(pos).astype(np.int64)
    frac = pos - idx_lo

    # Keep all mass strictly on j >= 1 so single-galaxy jumps never deposit at w = 0
    sub_one = idx_lo < 1
    if np.any(sub_one):
        np.add.at(pmf, np.ones(int(np.sum(sub_one)), dtype=np.int64), p_src[sub_one])
    valid = ~sub_one
    if np.any(valid):
        il = np.minimum(idx_lo[valid], n_fft - 2)
        fr = np.where(idx_lo[valid] >= n_fft - 2, 1.0, frac[valid])
        pv = p_src[valid]
        np.add.at(pmf, il, (1.0 - fr) * pv)
        np.add.at(pmf, il + 1, fr * pv)

    total = float(np.sum(pmf))
    if total <= 0.0:
        raise RuntimeError("Single-galaxy jump PMF normalization collapsed to zero")
    pmf /= total
    return pmf


def _build_tempered_gamma_pmf(
    n_fft: int,
    d_lambda: float,
    a_shape: float,
    w_star: float,
    w_min: float = 0.0,
) -> FloatArray:
    """Exact cell-integrated truncated Gamma jump PMF on ``w_j = j * d_lambda`` (``j >= 1``)."""
    edges_hi = (np.arange(1, n_fft, dtype=np.float64) + 0.5) * d_lambda
    edges_lo = np.empty_like(edges_hi)
    edges_lo[0] = 0.0
    edges_lo[1:] = edges_hi[:-1]
    if w_min > 0.0:
        edges_lo = np.maximum(edges_lo, w_min)
        edges_hi = np.maximum(edges_hi, w_min)
    cdf_hi = gammainc(a_shape, edges_hi / w_star)
    cdf_lo = gammainc(a_shape, edges_lo / w_star)
    mass = np.maximum(cdf_hi - cdf_lo, 0.0)
    total = float(np.sum(mass))
    if total <= 0.0:
        raise ValueError(
            f"Tempered-Gamma jump kernel has zero mass on grid (a={a_shape}, w_star={w_star}, w_min={w_min})"
        )
    pmf = np.zeros(n_fft, dtype=np.float64)
    pmf[1:] = mass / total
    return pmf


def _eval_schechter_beta_pdf(
    w_arr: FloatArray,
    alpha_sch: float,
    lambda_star_grp: float,
    lambda_min_grp: float,
    a_ap: float,
    b_ap: float,
) -> FloatArray:
    """Evaluate the unnormalized Schechter x Beta galaxy-group weight density."""
    t_01, wt_01 = _gauss_legendre_01(48)
    u_hi = np.where(w_arr >= lambda_min_grp, 1.0, w_arr / lambda_min_grp)
    u_mat = np.clip(u_hi[:, None] * (t_01[None, :] ** (1.0 / a_ap)), 1e-12, 1.0 - 1e-12)
    lam_mat = w_arr[:, None] / u_mat
    val = (
        ((lam_mat / lambda_star_grp) ** alpha_sch)
        * np.exp(-lam_mat / lambda_star_grp)
        * ((1.0 - u_mat) ** (b_ap - 1.0))
        / u_mat
    )
    pref = (u_hi**a_ap) / (a_ap * float(scipy_beta(a_ap, b_ap)))
    return np.asarray(pref * np.sum(wt_01[None, :] * val, axis=1), dtype=np.float64)


def _build_schechter_beta_pmf(
    n_fft: int,
    d_lambda: float,
    cfg: CompoundNegativeBinomialKernelConfig,
) -> FloatArray:
    """Build normalized Schechter x Beta galaxy-group jump PMF on ``w_j = j * d_lambda`` (``j >= 1``)."""
    grid = np.arange(n_fft, dtype=np.float64) * d_lambda
    w_floor = max(cfg.w_min, 0.5 * d_lambda)
    w_cap = min(float(grid[-1]), 30.0 * cfg.lambda_star_grp)
    active = (grid >= w_floor) & (grid <= w_cap)
    if not np.any(active):
        raise ValueError("Schechter x Beta galaxy-group kernel has no active grid cells")
    pmf = np.zeros(n_fft, dtype=np.float64)
    pmf[active] = np.maximum(
        _eval_schechter_beta_pdf(
            grid[active],
            cfg.alpha_sch,
            cfg.lambda_star_grp,
            cfg.lambda_min_grp,
            cfg.a_ap,
            cfg.b_ap,
        ),
        0.0,
    )
    total = float(np.sum(pmf))
    if total <= 0.0:
        raise ValueError("Schechter x Beta galaxy-group kernel normalization collapsed to zero")
    pmf /= total
    return pmf


def _evaluate_cox_levy_lognormal(
    mu_2h: float,
    cfg: CoxLevyLogNormalKernelConfig,
    d_lambda: float,
    lambda_max: float | None,
) -> SightlineDistributionResult:
    """Evaluate Paper I Cox-Levy + Log-Normal LSS distribution via 1D FFT + Gauss-Hermite."""
    mu_1g = cfg.f_1g * mu_2h
    mu_grp = (1.0 - cfg.f_1g) * mu_2h

    # Estimate safe FFT domain covering Log-Normal LSS tail up to weight ~ 1e-12
    if cfg.sigma_lss_sq > 0.0:
        sig_ln = math.sqrt(math.log1p(cfg.sigma_lss_sq))
        z_gh, p_gh = _gauss_hermite_nodes(cfg.n_gh_nodes)
        g_gh = np.exp(sig_ln * z_gh - 0.5 * sig_ln * sig_ln)
        sig_nodes = p_gh > 1e-12
        g_eff = float(np.max(g_gh[sig_nodes])) if np.any(sig_nodes) else float(np.max(g_gh))
    else:
        p_gh = np.array([1.0], dtype=np.float64)
        g_gh = np.array([1.0], dtype=np.float64)
        g_eff = 1.0

    w_eff_grp_est = (cfg.alpha_grp + 1.0) * cfg.w_star_grp
    if cfg.w_max_grp is not None:
        w_eff_grp_est = min(w_eff_grp_est, cfg.w_max_grp)
    var_1h_est = 0.6 * mu_1g + w_eff_grp_est * mu_grp
    tail_scale = cfg.w_star_grp if cfg.w_max_grp is None else min(cfg.w_star_grp, cfg.w_max_grp)
    l_safe = max(
        60.0,
        g_eff * mu_2h + 15.0 * math.sqrt(max(g_eff * var_1h_est, 1.0)) + 25.0 * tail_scale,
    )
    if lambda_max is not None:
        l_safe = max(l_safe, lambda_max)
    n_fft = _next_pow2(int(math.ceil(l_safe / d_lambda)))
    grid = np.arange(n_fft, dtype=np.float64) * d_lambda

    # Single-galaxy Levy measure nu_1g[j] = Nbar_1g * p_1g[j]
    nu_1g: FloatArray = np.zeros(n_fft, dtype=np.float64)
    if mu_1g > 0.0:
        pmf_1g = _deposit_p1g_on_fft_grid(n_fft, d_lambda, cfg.p_1g_grid, cfg.p_1g_weights)
        m1_1g = float(np.sum(grid * pmf_1g))
        nbar_1g = mu_1g / m1_1g
        nu_1g = nbar_1g * pmf_1g

    # Canonical cell-integrated galaxy-group Levy measure nu_grp[j] on j >= 1
    nu_grp: FloatArray = np.zeros(n_fft, dtype=np.float64)
    if mu_grp > 0.0:
        nu_unit = discrete_tempered_group_jump_weights(
            d_lambda,
            n_fft,
            cfg.alpha_grp,
            cfg.w_star_grp,
            w_min_grp=cfg.w_min_grp,
            w_max_grp=cfg.w_max_grp,
        )
        nu_grp = mu_grp * nu_unit

    nu_tot = nu_1g + nu_grp
    log_cf_tot = np.fft.rfft(nu_tot) - float(np.sum(nu_tot))

    # Gauss-Hermite mixture over Log-Normal LSS realization G
    phi_tot = np.sum(p_gh[:, None] * np.exp(g_gh[:, None] * log_cf_tot[None, :]), axis=0)
    pmf = np.fft.irfft(phi_tot, n=n_fft)
    norm_raw = float(np.sum(pmf))
    if not (math.isfinite(norm_raw) and abs(norm_raw - 1.0) < 1e-4):
        raise RuntimeError(f"Cox-Levy FFT normalization drift: {norm_raw:.8f}")
    pmf = np.maximum(pmf, 0.0)
    pmf /= float(np.sum(pmf))

    # Exact analytical moments of the discrete (possibly truncated) Levy measure + Log-Normal LSS
    m1_1h = float(np.sum(grid * nu_tot))
    var_1h = float(np.sum((grid**2) * nu_tot))
    mu3_1h = float(np.sum((grid**3) * nu_tot))
    s2 = cfg.sigma_lss_sq
    mean_exact = m1_1h
    var_exact = var_1h + s2 * (m1_1h**2)
    mu3_exact = mu3_1h + 3.0 * s2 * m1_1h * var_1h + (s2**3 + 3.0 * s2 * s2) * (m1_1h**3)

    cdf_full = np.clip(np.cumsum(pmf), 0.0, 1.0)
    upper_tail_full = np.clip(np.cumsum(pmf[::-1])[::-1], 0.0, 1.0)
    pdf_full = pmf / d_lambda

    if lambda_max is not None:
        n_out = min(n_fft, int(math.floor(lambda_max / d_lambda)) + 1)
        grid = grid[:n_out]
        pdf_full = pdf_full[:n_out]
        cdf_full = cdf_full[:n_out]
        upper_tail_full = upper_tail_full[:n_out]

    return SightlineDistributionResult(
        grid_lambda=grid,
        pdf=pdf_full,
        cdf=cdf_full,
        upper_tail=upper_tail_full,
        mean=mean_exact,
        variance=var_exact,
        dispersion_D_lambda=var_exact / mean_exact,
        third_central_moment=mu3_exact,
        kernel_type="cox_levy_lognormal",
        zero_atom_mass=float(pmf[0]),
    )


def _evaluate_compound_negative_binomial(
    mu_2h: float,
    cfg: CompoundNegativeBinomialKernelConfig,
    d_lambda: float,
    lambda_max: float | None,
) -> SightlineDistributionResult:
    """Evaluate Compound Negative Binomial sightline distribution via 1D FFT."""
    scale_grp = cfg.lambda_star_grp if cfg.group_kernel_type == "schechter_beta" else cfg.w_star
    std_est = math.sqrt(max(mu_2h * max(scale_grp, 1.0) + cfg.xi_hh_ww * (mu_2h**2), 1.0))
    l_safe = max(60.0, mu_2h + 18.0 * std_est + 30.0 * scale_grp)
    if lambda_max is not None:
        l_safe = max(l_safe, lambda_max)
    n_fft = _next_pow2(int(math.ceil(l_safe / d_lambda)))
    grid = np.arange(n_fft, dtype=np.float64) * d_lambda

    pmf_1g = _deposit_p1g_on_fft_grid(n_fft, d_lambda, cfg.p_1g_grid, cfg.p_1g_weights)
    if cfg.group_kernel_type == "tempered_gamma":
        pmf_grp = _build_tempered_gamma_pmf(n_fft, d_lambda, cfg.a_w, cfg.w_star, w_min=cfg.w_min)
    else:
        pmf_grp = _build_schechter_beta_pmf(n_fft, d_lambda, cfg)

    pw = cfg.f_1g * pmf_1g + (1.0 - cfg.f_1g) * pmf_grp
    pw /= float(np.sum(pw))

    m1 = float(np.sum(grid * pw))
    m2 = float(np.sum((grid**2) * pw))
    m3 = float(np.sum((grid**3) * pw))
    nbar_2h = mu_2h / m1

    phi_w = np.fft.rfft(pw)
    xi = cfg.xi_hh_ww
    if xi < 1e-8:
        phi_tot = np.exp(nbar_2h * (phi_w - 1.0))
    else:
        phi_tot = (1.0 + nbar_2h * xi * (1.0 - phi_w)) ** (-1.0 / xi)

    pmf = np.fft.irfft(phi_tot, n=n_fft)
    norm_raw = float(np.sum(pmf))
    if not (math.isfinite(norm_raw) and abs(norm_raw - 1.0) < 1e-4):
        raise RuntimeError(f"Compound NB FFT normalization drift: {norm_raw:.8f}")
    pmf = np.maximum(pmf, 0.0)
    pmf /= float(np.sum(pmf))

    # Exact analytical central moments of Compound Negative Binomial
    mean_exact = nbar_2h * m1
    var_exact = nbar_2h * m2 + xi * (mean_exact**2)
    mu3_exact = (
        nbar_2h * m3
        + 3.0 * xi * mean_exact * (nbar_2h * m2)
        + 2.0 * (xi**2) * (mean_exact**3)
    )

    cdf_full = np.clip(np.cumsum(pmf), 0.0, 1.0)
    upper_tail_full = np.clip(np.cumsum(pmf[::-1])[::-1], 0.0, 1.0)
    pdf_full = pmf / d_lambda

    if lambda_max is not None:
        n_out = min(n_fft, int(math.floor(lambda_max / d_lambda)) + 1)
        grid = grid[:n_out]
        pdf_full = pdf_full[:n_out]
        cdf_full = cdf_full[:n_out]
        upper_tail_full = upper_tail_full[:n_out]

    return SightlineDistributionResult(
        grid_lambda=grid,
        pdf=pdf_full,
        cdf=cdf_full,
        upper_tail=upper_tail_full,
        mean=mean_exact,
        variance=var_exact,
        dispersion_D_lambda=var_exact / mean_exact,
        third_central_moment=mu3_exact,
        kernel_type="compound_negative_binomial",
        zero_atom_mass=float(pmf[0]),
    )


def _solve_offset_lognormal_mu0(mu_2h: float, b_0: float, sigma_ln: float) -> float:
    """Invert exact truncated offset log-normal log-mean ``mu_0`` for ``E[lambda_2h] == mu_2h``."""
    target = mu_2h + b_0
    log_t = math.log(target)
    log_b = math.log(b_0)
    half_s2 = 0.5 * sigma_ln * sigma_ln
    inv_s = 1.0 / sigma_ln
    mu_0 = log_t - half_s2

    for _ in range(15):
        z0 = (log_b - mu_0) * inv_s
        u1 = sigma_ln - z0
        u0 = -z0
        lp1 = float(log_ndtr(u1))
        lp0 = float(log_ndtr(u0))
        f_val = mu_0 + half_s2 + lp1 - lp0 - log_t
        if abs(f_val) < 1e-13:
            break
        m1 = math.exp(min(max(-0.5 * u1 * u1 - _HALF_LOG2PI - lp1, -50.0), 50.0))
        m0 = math.exp(min(max(-0.5 * u0 * u0 - _HALF_LOG2PI - lp0, -50.0), 50.0))
        df = min(max(1.0 + (m1 - m0) * inv_s, 0.05), 1.05)
        mu_0 -= f_val / df
    return mu_0


def _evaluate_offset_lognormal(
    mu_2h: float,
    cfg: OffsetLogNormalKernelConfig,
    d_lambda: float,
    lambda_max: float | None,
) -> SightlineDistributionResult:
    """Evaluate truncated offset log-normal distribution on ``lambda_2h >= 0``."""
    b_0 = cfg.b_0
    s = cfg.sigma_ln
    mu_0 = cfg.mu_0 if cfg.mu_0 is not None else _solve_offset_lognormal_mu0(mu_2h, b_0, s)

    z0 = (math.log(b_0) - mu_0) / s
    lp0 = float(log_ndtr(-z0))
    m1 = math.exp(mu_0 + 0.5 * s * s + float(log_ndtr(s - z0)) - lp0)
    m2 = math.exp(2.0 * mu_0 + 2.0 * s * s + float(log_ndtr(2.0 * s - z0)) - lp0)
    m3 = math.exp(3.0 * mu_0 + 4.5 * s * s + float(log_ndtr(3.0 * s - z0)) - lp0)

    mean_exact = m1 - b_0
    var_exact = max(m2 - m1 * m1, 0.0)
    mu3_exact = m3 - 3.0 * m2 * m1 + 2.0 * (m1**3)

    l_max = (
        lambda_max
        if lambda_max is not None
        else max(60.0, mean_exact + 18.0 * math.sqrt(max(var_exact, 1.0)), math.exp(mu_0 + 6.5 * s))
    )
    n_grid = int(math.ceil(l_max / d_lambda)) + 1
    grid = np.arange(n_grid, dtype=np.float64) * d_lambda

    y = grid + b_0
    z = (np.log(y) - mu_0) / s
    z0_mass = math.exp(lp0)
    pdf = np.exp(-0.5 * z * z) / (y * math.sqrt(2.0 * math.pi) * s * z0_mass)
    upper_tail = np.clip(np.asarray(ndtr(-z), dtype=np.float64) / z0_mass, 0.0, 1.0)
    upper_tail[0] = 1.0
    cdf = np.clip(1.0 - upper_tail, 0.0, 1.0)

    return SightlineDistributionResult(
        grid_lambda=grid,
        pdf=pdf,
        cdf=cdf,
        upper_tail=upper_tail,
        mean=mean_exact,
        variance=var_exact,
        dispersion_D_lambda=var_exact / mean_exact,
        third_central_moment=mu3_exact,
        kernel_type="offset_lognormal",
        zero_atom_mass=0.0,
    )


def _emg_pdf_untruncated(x: FloatArray, mu_g: float, sig_g: float, tau: float) -> FloatArray:
    """Overflow-safe untruncated EMG density via ``scipy.special.erfcx``."""
    z = (x - mu_g) / sig_g
    u = (mu_g + tau * sig_g * sig_g - x) / (_SQRT2 * sig_g)
    out = np.empty_like(x, dtype=np.float64)
    pos = u >= 0.0
    if np.any(pos):
        out[pos] = 0.5 * tau * np.exp(-0.5 * z[pos] * z[pos]) * erfcx(u[pos])
    neg = ~pos
    if np.any(neg):
        arg = 0.5 * tau * (2.0 * mu_g + tau * sig_g * sig_g - 2.0 * x[neg])
        out[neg] = tau * np.exp(arg) - 0.5 * tau * np.exp(-0.5 * z[neg] * z[neg]) * erfcx(-u[neg])
    return np.maximum(out, 0.0)


def _emg_upper_tail_untruncated(x: FloatArray, mu_g: float, sig_g: float, tau: float) -> FloatArray:
    """Overflow-safe untruncated EMG upper-tail probability ``P(X >= x)``."""
    z = (x - mu_g) / sig_g
    u = (mu_g + tau * sig_g * sig_g - x) / (_SQRT2 * sig_g)
    tail = np.empty_like(x, dtype=np.float64)
    pos = u >= 0.0
    if np.any(pos):
        tail[pos] = 0.5 * np.exp(-0.5 * z[pos] * z[pos]) * erfcx(u[pos])
    neg = ~pos
    if np.any(neg):
        arg = 0.5 * tau * (2.0 * mu_g + tau * sig_g * sig_g - 2.0 * x[neg])
        tail[neg] = np.exp(arg) - 0.5 * np.exp(-0.5 * z[neg] * z[neg]) * erfcx(-u[neg])
    return np.clip(np.asarray(ndtr(-z), dtype=np.float64) + tail, 0.0, 1.0)


def _emg_truncated_raw_integrals(
    mu_g: float,
    sig_g: float,
    tau: float,
) -> tuple[float, float, float, float]:
    """Exact truncated EMG integrals ``I_k = int_0^inf x^k P_EMG(x) dx`` for ``k = 0..3``."""
    a = -mu_g / sig_g
    phi0 = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    j0 = float(ndtr(-a))
    j1 = mu_g * j0 + sig_g * phi0
    j2 = (mu_g * mu_g + sig_g * sig_g) * j0 + mu_g * sig_g * phi0
    j3 = (mu_g**3 + 3.0 * mu_g * sig_g * sig_g) * j0 + (mu_g * mu_g + 2.0 * sig_g * sig_g) * sig_g * phi0
    p0 = float(_emg_pdf_untruncated(np.array([0.0], dtype=np.float64), mu_g, sig_g, tau)[0])
    i0 = j0 + p0 / tau
    i1 = j1 + i0 / tau
    i2 = j2 + 2.0 * i1 / tau
    i3 = j3 + 3.0 * i2 / tau
    return i0, i1, i2, i3


def _solve_truncated_emg_mu_g(mu_2h: float, sig_g: float, tau: float) -> float:
    """Solve ``mu_g`` so the zero-truncated EMG mean equals ``mu_2h``."""
    inv_tau = 1.0 / tau
    if mu_2h <= inv_tau:
        raise ValueError(
            f"Truncated EMG requires mu_2h ({mu_2h:.4g}) > 1 / tau ({inv_tau:.4g})"
        )

    def _residual(mg: float) -> float:
        i0, i1, _, _ = _emg_truncated_raw_integrals(mg, sig_g, tau)
        return i1 / i0 - mu_2h

    guess = mu_2h - inv_tau
    lo = guess - 4.0 * sig_g
    hi = guess + 4.0 * sig_g
    while _residual(lo) > 0.0:
        lo -= 6.0 * sig_g
        if lo < -200.0 * sig_g:
            raise RuntimeError("Failed to bracket lower mu_g for truncated EMG")
    while _residual(hi) < 0.0:
        hi += 6.0 * sig_g
    return float(brentq(_residual, lo, hi, xtol=1e-13, rtol=1e-13))


def _evaluate_emg_or_exponential(
    mu_2h: float,
    cfg: EmgOrExponentialKernelConfig,
    d_lambda: float,
    lambda_max: float | None,
) -> SightlineDistributionResult:
    """Evaluate Costanzi-style exponential or Grandis-style EMG benchmark kernel."""
    if cfg.variant == "zero_inflated_exponential":
        f0 = cfg.f_zero
        one_m_f0 = 1.0 - f0
        if cfg.tau is None:
            lam_0 = 0.0 if cfg.lambda_0 is None else cfg.lambda_0
            inv_tau = mu_2h / one_m_f0 - lam_0
            if inv_tau <= 0.0:
                raise ValueError(
                    f"zero_inflated_exponential requires mu_2h / (1 - f_zero) > lambda_0; "
                    f"got mu_2h={mu_2h}, f_zero={f0}, lambda_0={lam_0}"
                )
            tau = 1.0 / inv_tau
        elif cfg.lambda_0 is None:
            tau = cfg.tau
            lam_0 = mu_2h / one_m_f0 - 1.0 / tau
            if lam_0 < 0.0:
                raise ValueError(
                    f"Cannot achieve mu_2h={mu_2h} with fixed tau={tau} and f_zero={f0} (lambda_0 < 0)"
                )
        else:
            tau = cfg.tau
            lam_0 = cfg.lambda_0

        inv_t = 1.0 / tau
        e1 = lam_0 + inv_t
        e2 = lam_0 * lam_0 + 2.0 * lam_0 * inv_t + 2.0 * inv_t * inv_t
        e3 = lam_0**3 + 3.0 * lam_0 * lam_0 * inv_t + 6.0 * lam_0 * inv_t * inv_t + 6.0 * inv_t**3
        m1 = one_m_f0 * e1
        m2 = one_m_f0 * e2
        m3 = one_m_f0 * e3
        mean_exact = m1
        var_exact = max(m2 - m1 * m1, 0.0)
        mu3_exact = m3 - 3.0 * m2 * m1 + 2.0 * (m1**3)

        l_max = lambda_max if lambda_max is not None else max(60.0, lam_0 + 28.0 * inv_t)
        n_grid = int(math.ceil(l_max / d_lambda)) + 1
        grid = np.arange(n_grid, dtype=np.float64) * d_lambda

        above = grid >= lam_0
        pdf = np.where(above, one_m_f0 * tau * np.exp(-tau * np.maximum(grid - lam_0, 0.0)), 0.0)
        upper_tail = np.where(
            above,
            one_m_f0 * np.exp(-tau * np.maximum(grid - lam_0, 0.0)),
            one_m_f0,
        )
        upper_tail[0] = 1.0
        cdf = np.clip(1.0 - upper_tail, 0.0, 1.0)
        cdf[0] = f0

        return SightlineDistributionResult(
            grid_lambda=grid,
            pdf=pdf,
            cdf=cdf,
            upper_tail=upper_tail,
            mean=mean_exact,
            variance=var_exact,
            dispersion_D_lambda=var_exact / mean_exact,
            third_central_moment=mu3_exact,
            kernel_type="emg_or_exponential",
            zero_atom_mass=f0,
        )

    # Grandis-style Exponentially Modified Gaussian (EMG)
    sig_g = cfg.sigma_gauss
    tau = cfg.tau if cfg.tau is not None else 1.0 / (cfg.emg_exp_fraction * mu_2h)
    inv_t = 1.0 / tau
    if cfg.truncate_zero:
        mu_g = _solve_truncated_emg_mu_g(mu_2h, sig_g, tau)
        i0, i1, i2, i3 = _emg_truncated_raw_integrals(mu_g, sig_g, tau)
        m1 = i1 / i0
        m2 = i2 / i0
        m3 = i3 / i0
        mean_exact = m1
        var_exact = max(m2 - m1 * m1, 0.0)
        mu3_exact = m3 - 3.0 * m2 * m1 + 2.0 * (m1**3)
        norm_factor = i0
    else:
        mu_g = mu_2h - inv_t
        mean_exact = mu_g + inv_t
        var_exact = sig_g * sig_g + inv_t * inv_t
        mu3_exact = 2.0 * (inv_t**3)
        norm_factor = 1.0

    l_max = (
        lambda_max
        if lambda_max is not None
        else max(60.0, mean_exact + 18.0 * math.sqrt(max(var_exact, 1.0)) + 25.0 * inv_t)
    )
    n_grid = int(math.ceil(l_max / d_lambda)) + 1
    grid = np.arange(n_grid, dtype=np.float64) * d_lambda

    pdf = _emg_pdf_untruncated(grid, mu_g, sig_g, tau) / norm_factor
    upper_tail = np.clip(_emg_upper_tail_untruncated(grid, mu_g, sig_g, tau) / norm_factor, 0.0, 1.0)
    if cfg.truncate_zero:
        upper_tail[0] = 1.0
    cdf = np.clip(1.0 - upper_tail, 0.0, 1.0)

    return SightlineDistributionResult(
        grid_lambda=grid,
        pdf=pdf,
        cdf=cdf,
        upper_tail=upper_tail,
        mean=mean_exact,
        variance=var_exact,
        dispersion_D_lambda=var_exact / mean_exact,
        third_central_moment=mu3_exact,
        kernel_type="emg_or_exponential",
        zero_atom_mass=0.0,
    )


@timed
def evaluate_sightline_distribution(
    mu_2h: float,
    config: SightlineDistributionConfig | dict[str, Any],
    *,
    d_lambda: float = 0.05,
    lambda_max: float | None = None,
) -> SightlineDistributionResult:
    """Evaluate ``P(lambda_2h)`` polymorphically for any sightline kernel configuration.

    Args:
        mu_2h: Mean sightline richness ``mu_2h > 0`` around a host halo or random sightline.
        config: Concrete config model in ``SightlineDistributionConfig`` or a plain dict
            containing a valid ``kernel_type`` discriminator.
        d_lambda: Uniform richness grid spacing ``Delta lambda > 0`` (default ``0.05``).
        lambda_max: Optional upper richness bound of the returned grid. When ``None``,
            an automatic domain covering the upper tail to ``< 1e-10`` is chosen.

    Returns:
        ``SightlineDistributionResult`` containing ``grid_lambda``, ``pdf``, ``cdf``,
        ``upper_tail``, exact analytical moments, and fast interpolation helpers.

    Raises:
        ValueError: If ``mu_2h <= 0``, ``d_lambda <= 0``, or ``lambda_max <= 0``.
        pydantic.ValidationError: If ``config`` fails strict discriminated-union validation.
    """
    if not (math.isfinite(mu_2h) and mu_2h > 0.0):
        raise ValueError(f"mu_2h must be finite and positive, got {mu_2h}")
    if not (math.isfinite(d_lambda) and d_lambda > 0.0):
        raise ValueError(f"d_lambda must be finite and positive, got {d_lambda}")
    if lambda_max is not None and not (math.isfinite(lambda_max) and lambda_max > 0.0):
        raise ValueError(f"lambda_max must be finite and positive, got {lambda_max}")

    cfg = parse_sightline_distribution_config(config)

    if isinstance(cfg, CoxLevyLogNormalKernelConfig):
        return _evaluate_cox_levy_lognormal(mu_2h, cfg, d_lambda, lambda_max)
    if isinstance(cfg, CompoundNegativeBinomialKernelConfig):
        return _evaluate_compound_negative_binomial(mu_2h, cfg, d_lambda, lambda_max)
    if isinstance(cfg, OffsetLogNormalKernelConfig):
        return _evaluate_offset_lognormal(mu_2h, cfg, d_lambda, lambda_max)
    if isinstance(cfg, EmgOrExponentialKernelConfig):
        return _evaluate_emg_or_exponential(mu_2h, cfg, d_lambda, lambda_max)
    raise TypeError(f"Unsupported sightline distribution config: {type(cfg)!r}")
