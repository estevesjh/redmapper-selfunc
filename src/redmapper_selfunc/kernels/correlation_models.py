"""Unified 3D spatial correlation backends and window operators for xi_ll and xi_cl.

Implements Layer 2 spatial correlation models shared identically by both the
random-sightline richness auto-correlation ``xi_{lambda lambda}(R, pi)`` and the
cluster-richness cross-correlation ``xi_{c lambda}(R, pi)``:

- **Cosmology-dependent halo model** (``CosmologyDependentCorrelationConfig``):
  Evaluates ``CLensPy`` linear or nonlinear ``xi_mm(r, z)`` and Tinker (2010)
  halo bias ``b(M, z)`` in an explicit fiducial flat-LCDM cosmology (via
  ``CosmologyConfig`` or an ``astropy.cosmology.FlatLambdaCDM`` instance),
  coupled to a single shared richness-bias parameter ``b_bar_lambda(z)``.
- **Cosmology-free empirical 3D kernels** (``ExpPLCorrelationConfig`` and
  ``TwoCompEmpiricalCorrelationConfig``):
  Evaluate 3D clustering and outer-ring inward transfer directly from survey
  observables with zero halo mass function, zero halo bias, and zero ``CLensPy``
  calls.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import least_squares, minimize_scalar

from redmapper_selfunc.cosmology.background import (
    CosmologyBundle,
    cosmology_bundle_from_astropy,
    get_cosmology_bundle,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_STRICT_MODEL_CFG = ConfigDict(extra="forbid", validate_assignment=True)
_STRICT_COSMO_MODEL_CFG = ConfigDict(
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Pydantic configuration schemas (strictly blind: extra="forbid")
# ---------------------------------------------------------------------------


class LineOfSightWindowConfig(BaseModel):
    """Unified single-sightline ``w_z(pi)`` and exact pair ``[w_z * w_z](pi)`` window.

    Parameterized on the normalized **single-sightline** line-of-sight window
    ``w_z(pi)`` in comoving ``h^-1 Mpc``, supporting either a single Gaussian
    (``sigma_pi_1w_hiMpc``) or a two-Gaussian core-plus-wing mixture
    ``(sigma_core_1w_hiMpc, sigma_wing_1w_hiMpc, f_wing)``. The pair window
    ``[w_z * w_z](pi)`` entering ``xi_{lambda lambda}(R, pi)`` is constructed
    via exact analytic self-convolution (a single Gaussian of width
    ``sqrt(2) * sigma_pi_1w`` or an exact 3-Gaussian mixture with weights
    ``(1 - f)^2, 2 f (1 - f), f^2``).

    Attributes:
        window_type: Window family, ``"gaussian"`` or ``"two_gaussian"``.
        sigma_pi_1w_hiMpc: Single-sightline Gaussian standard deviation in
            h^-1 Mpc (used when ``window_type == "gaussian"``).
        sigma_core_1w_hiMpc: Single-sightline core Gaussian standard deviation
            in h^-1 Mpc (required when ``window_type == "two_gaussian"``).
        sigma_wing_1w_hiMpc: Single-sightline wing Gaussian standard deviation
            in h^-1 Mpc (required when ``window_type == "two_gaussian"``).
        f_wing: Single-sightline wing mixture fraction in ``[0, 1]`` for
            ``"two_gaussian"``.
    """

    model_config = _STRICT_MODEL_CFG

    window_type: Literal["gaussian", "two_gaussian"] = "gaussian"
    sigma_pi_1w_hiMpc: float = Field(default=60.0, gt=0.0)
    sigma_core_1w_hiMpc: float | None = Field(default=None, gt=0.0)
    sigma_wing_1w_hiMpc: float | None = Field(default=None, gt=0.0)
    f_wing: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_window_params(self) -> LineOfSightWindowConfig:
        if self.window_type == "gaussian":
            if (
                self.sigma_core_1w_hiMpc is not None
                or self.sigma_wing_1w_hiMpc is not None
                or self.f_wing != 0.0
            ):
                raise ValueError(
                    "Gaussian LineOfSightWindowConfig forbids two_gaussian parameters "
                    "(sigma_core_1w_hiMpc, sigma_wing_1w_hiMpc, f_wing)."
                )
        else:
            if self.sigma_core_1w_hiMpc is None or self.sigma_wing_1w_hiMpc is None:
                raise ValueError(
                    "two_gaussian LineOfSightWindowConfig requires both "
                    "sigma_core_1w_hiMpc and sigma_wing_1w_hiMpc."
                )
            if self.sigma_wing_1w_hiMpc < self.sigma_core_1w_hiMpc:
                raise ValueError(
                    "sigma_wing_1w_hiMpc must be >= sigma_core_1w_hiMpc so the "
                    "wing component is at least as broad as the core."
                )
        return self

    @classmethod
    def gaussian(cls, sigma_pi_1w_hiMpc: float = 60.0) -> LineOfSightWindowConfig:
        """Construct a single-Gaussian single-sightline line-of-sight window."""
        return cls(window_type="gaussian", sigma_pi_1w_hiMpc=sigma_pi_1w_hiMpc)

    @classmethod
    def two_gaussian(
        cls,
        *,
        sigma_core_1w_hiMpc: float,
        sigma_wing_1w_hiMpc: float,
        f_wing: float,
    ) -> LineOfSightWindowConfig:
        """Construct a two-Gaussian single-sightline core-plus-wing window."""
        return cls(
            window_type="two_gaussian",
            sigma_core_1w_hiMpc=sigma_core_1w_hiMpc,
            sigma_wing_1w_hiMpc=sigma_wing_1w_hiMpc,
            f_wing=f_wing,
        )

    def components(self, *, single_sightline: bool = False) -> tuple[tuple[float, float], ...]:
        """Return Gaussian mixture ``((weight, sigma_hiMpc), ...)``.

        Args:
            single_sightline: If ``True``, return the single-sightline window
                ``w_z(pi)`` components directly. If ``False``, return the exact
                analytic self-convolution ``[w_z * w_z](pi)`` components
                (1 Gaussian for ``gaussian``; 3 Gaussians for ``two_gaussian``).

        Returns:
            Tuple of ``(weight, sigma_hiMpc)`` pairs summing to unit weight.
        """
        if self.window_type == "gaussian":
            sig = self.sigma_pi_1w_hiMpc if single_sightline else _SQRT2 * self.sigma_pi_1w_hiMpc
            return ((1.0, sig),)
        assert self.sigma_core_1w_hiMpc is not None and self.sigma_wing_1w_hiMpc is not None
        f_w = self.f_wing
        sig_c = self.sigma_core_1w_hiMpc
        sig_w = self.sigma_wing_1w_hiMpc
        if single_sightline:
            return (
                (1.0 - f_w, sig_c),
                (f_w, sig_w),
            )
        # Exact self-convolution of (1 - f) N(0, sig_c^2) + f N(0, sig_w^2)
        return (
            ((1.0 - f_w) ** 2, _SQRT2 * sig_c),
            (2.0 * f_w * (1.0 - f_w), math.hypot(sig_c, sig_w)),
            (f_w * f_w, _SQRT2 * sig_w),
        )

    def max_sigma_hiMpc(self, *, single_sightline: bool = False) -> float:
        """Maximum Gaussian component width in h^-1 Mpc."""
        return max(sig for _, sig in self.components(single_sightline=single_sightline))


class MeasuredRichnessBiasConfig(BaseModel):
    """Measured constant richness-weighted bias ``b_bar_lambda`` for a redshift slice.

    Attributes:
        source: Discriminator tag ``"measured"``.
        b_bar_lambda: Measured effective richness bias ``b_bar_lambda > 0``.
        b_bar_lambda_err: Optional 1-sigma uncertainty on ``b_bar_lambda``.
    """

    model_config = _STRICT_MODEL_CFG

    source: Literal["measured"] = "measured"
    b_bar_lambda: float = Field(gt=0.0)
    b_bar_lambda_err: float | None = Field(default=None, ge=0.0)

    def evaluate(self, z: FloatArray | float) -> FloatArray:
        """Evaluate ``b_bar_lambda(z)`` (constant across the slice)."""
        z_arr = np.asarray(z, dtype=np.float64)
        return np.full(z_arr.shape, self.b_bar_lambda, dtype=np.float64)


class PowerLawRichnessBiasConfig(BaseModel):
    """Parametric redshift evolution ``b_bar_lambda(z) = b_piv * [(1+z)/(1+z_piv)]^gamma_z``.

    Attributes:
        source: Discriminator tag ``"power_law"``.
        b_piv: Richness bias amplitude at ``z = z_piv``.
        gamma_z: Redshift evolution exponent in ``(1 + z) / (1 + z_piv)``.
        z_piv: Pivot redshift (default ``0.45``).
    """

    model_config = _STRICT_MODEL_CFG

    source: Literal["power_law"] = "power_law"
    b_piv: float = Field(gt=0.0)
    gamma_z: float = 0.0
    z_piv: float = Field(default=0.45, ge=0.0)

    def evaluate(self, z: FloatArray | float) -> FloatArray:
        """Evaluate ``b_bar_lambda(z) = b_piv * ((1 + z) / (1 + z_piv)) ** gamma_z``."""
        z_arr = np.asarray(z, dtype=np.float64)
        return np.asarray(
            self.b_piv * np.power((1.0 + z_arr) / (1.0 + self.z_piv), self.gamma_z),
            dtype=np.float64,
        )


RichnessBiasConfig = Annotated[
    MeasuredRichnessBiasConfig | PowerLawRichnessBiasConfig,
    Field(discriminator="source"),
]


class CosmologyDependentCorrelationConfig(BaseModel):
    """Cosmology-dependent halo-model 3D correlation backend powered by ``CLensPy``.

    Note:
        Fixed-cosmology evaluations of this configuration use a **fiducial**
        flat-LCDM cosmology via ``CLensPy`` (linear or Halofit nonlinear
        ``PkGrid``, ``TwoHaloTerm``, and Tinker 2010 ``BiasModel``). When
        sampling cosmological parameters, instantiate a fresh configuration
        (or pass a live ``CosmologyBundle``) at each trial cosmology.

    Attributes:
        mode: Discriminator tag ``"cosmology_dependent"``.
        cosmology: Flat-LCDM parameter configuration.
        astropy_cosmo: Optional ``astropy.cosmology.FlatLambdaCDM`` instance
            passed directly into ``CLensPy`` (takes precedence over
            ``cosmology`` background parameters ``H0, Omega_m0, Omega_b0``).
        power_spectrum: Matter power spectrum mode, ``"nonlinear"`` or
            ``"linear"``.
        richness_bias: Shared richness-bias model ``b_bar_lambda(z)`` used by
            both ``xi_{lambda lambda}`` and ``xi_{c lambda}``.
        exclusion_mass_hiMsun: Reference halo mass ``M_200m`` in ``h^-1 Msun``
            setting the default two-halo exclusion scale
            ``r_excl = 2 * R_200m(M_excl)`` for ``xi_{lambda lambda}``.
        los_window: Unified line-of-sight pair window ``[w_z * w_z](pi)``.
        cosmology_note: Explicit metadata note flagging fiducial-cosmology
            evaluation.
    """

    model_config = _STRICT_COSMO_MODEL_CFG

    mode: Literal["cosmology_dependent"] = "cosmology_dependent"
    cosmology: CosmologyConfig = Field(default_factory=CosmologyConfig)
    astropy_cosmo: FlatLambdaCDM | None = Field(default=None, exclude=True)
    power_spectrum: Literal["nonlinear", "linear"] = "nonlinear"
    richness_bias: RichnessBiasConfig = Field(
        default_factory=lambda: MeasuredRichnessBiasConfig(b_bar_lambda=1.5)
    )
    exclusion_mass_hiMsun: float = Field(default=1.0e13, gt=0.0)
    los_window: LineOfSightWindowConfig = Field(default_factory=LineOfSightWindowConfig)
    cosmology_note: str = Field(
        default=(
            "Evaluated in a fiducial flat-LCDM cosmology via CLensPy "
            "(Tinker 2010 bias + PkGrid); re-evaluate live during cosmological inference."
        )
    )

    @model_validator(mode="after")
    def _sync_astropy_cosmology(self) -> CosmologyDependentCorrelationConfig:
        if self.astropy_cosmo is not None:
            if not isinstance(self.astropy_cosmo, FlatLambdaCDM):
                raise TypeError(
                    "astropy_cosmo must be an astropy.cosmology.FlatLambdaCDM instance."
                )
            h0 = float(self.astropy_cosmo.H0.value)
            om0 = float(self.astropy_cosmo.Om0)
            ob0_raw = getattr(self.astropy_cosmo, "Ob0", None)
            if ob0_raw is not None and float(ob0_raw) > 0.005:
                ob0 = float(ob0_raw)
            else:
                ob0 = min(0.048, 0.20 * om0)

            if "cosmology" in self.model_fields_set:
                sig8 = self.cosmology.sigma_8
                ns = self.cosmology.n_s
            else:
                sig8 = float(getattr(self.astropy_cosmo, "sigma8", self.cosmology.sigma_8))
                ns = float(getattr(self.astropy_cosmo, "n_s", self.cosmology.n_s))

            synced = CosmologyConfig(
                H0=h0,
                Omega_m0=om0,
                Omega_b0=ob0,
                sigma_8=sig8,
                n_s=ns,
            )
            object.__setattr__(self, "cosmology", synced)
        return self

    @classmethod
    def from_astropy(
        cls,
        cosmo: FlatLambdaCDM,
        *,
        sigma_8: float = 0.81,
        n_s: float = 0.96,
        power_spectrum: Literal["nonlinear", "linear"] = "nonlinear",
        richness_bias: RichnessBiasConfig | None = None,
        exclusion_mass_hiMsun: float = 1.0e13,
        los_window: LineOfSightWindowConfig | None = None,
    ) -> CosmologyDependentCorrelationConfig:
        """Construct a cosmology-dependent backend directly from an Astropy cosmology."""
        ob0_raw = getattr(cosmo, "Ob0", None)
        om0 = float(cosmo.Om0)
        ob0 = float(ob0_raw) if (ob0_raw is not None and float(ob0_raw) > 0.005) else min(0.048, 0.20 * om0)
        cfg = CosmologyConfig(
            H0=float(cosmo.H0.value),
            Omega_m0=om0,
            Omega_b0=ob0,
            sigma_8=float(sigma_8),
            n_s=float(n_s),
        )
        return cls(
            cosmology=cfg,
            astropy_cosmo=cosmo,
            power_spectrum=power_spectrum,
            richness_bias=richness_bias or MeasuredRichnessBiasConfig(b_bar_lambda=1.5),
            exclusion_mass_hiMsun=exclusion_mass_hiMsun,
            los_window=los_window or LineOfSightWindowConfig(),
        )

    def resolve_cosmology_bundle(
        self,
        cosmo_bundle: CosmologyBundle | None = None,
    ) -> CosmologyBundle:
        """Return ``cosmo_bundle`` if supplied, else build/fetch the cached CLensPy bundle."""
        if cosmo_bundle is not None:
            return cosmo_bundle
        if self.astropy_cosmo is not None:
            return cosmology_bundle_from_astropy(
                self.astropy_cosmo,
                sigma_8=self.cosmology.sigma_8,
                n_s=self.cosmology.n_s,
            )
        return get_cosmology_bundle(self.cosmology)


class ExpPLCorrelationConfig(BaseModel):
    """Cosmology-free exponentially cut power-law 3D correlation backend (``ExpPL``).

    Evaluates ``xi_lss(r) = A * (r / r_0)^(-gamma) * exp(-r / r_cut)`` directly
    inside both ``xi_{lambda lambda}`` and ``xi_{c lambda}`` with zero cosmology
    dependence and zero ``CLensPy`` calls.

    Attributes:
        mode: Discriminator tag ``"cosmology_free_exppl"``.
        amplitude: Dimensionless correlation amplitude ``A`` at ``r = r_0``.
        gamma: Power-law slope ``0 < gamma < 3`` (ensuring finite 3D window
            convolution at ``r -> 0``).
        r_0_hiMpc: Pivot separation ``r_0`` in h^-1 Mpc (default ``10.0``).
        r_cut_hiMpc: Large-scale exponential cutoff ``r_cut`` in h^-1 Mpc
            (default ``60.0``).
        cluster_amplitude: Optional separate 3D amplitude for direct
            ``xi_{c lambda}^{2h}`` evaluation when not using outer-ring transfer.
            Defaults to ``amplitude``.
        los_window: Unified line-of-sight pair window ``[w_z * w_z](pi)``.
        cosmology_note: Metadata note confirming zero cosmology dependence.
    """

    model_config = _STRICT_MODEL_CFG

    mode: Literal["cosmology_free_exppl"] = "cosmology_free_exppl"
    amplitude: float = Field(gt=0.0)
    gamma: float = Field(default=1.60, gt=0.0, lt=3.0)
    r_0_hiMpc: float = Field(default=10.0, gt=0.0)
    r_cut_hiMpc: float = Field(default=60.0, gt=0.0)
    cluster_amplitude: float | None = Field(default=None, gt=0.0)
    los_window: LineOfSightWindowConfig = Field(default_factory=LineOfSightWindowConfig)
    cosmology_note: str = Field(
        default=(
            "Cosmology-free empirical ExpPL 3D correlation; zero dependence on "
            "halo mass function, halo bias, or matter power spectrum."
        )
    )


class TwoCompEmpiricalCorrelationConfig(BaseModel):
    """Cosmology-free two-component 3D correlation (Plummer 1-halo + ExpPL 2-halo).

    Evaluates::

        xi_lss(r) = A_2h * {
            (A_1h / A_2h) * [1 + (r / r_1h)^2]^(-3/2)
            + (r / r_0)^(-gamma) * exp(-r / r_cut)
        }

    Cleanly separates the small-scale intra-halo Plummer core from the pure
    2-halo ``ExpPL`` tail used for ``xi_{lambda lambda}^{lss}(0, 0)`` and
    ``xi_{c lambda}^{2h}(R, pi)`` with zero ``CLensPy`` calls.

    Attributes:
        mode: Discriminator tag ``"cosmology_free_twocomp"``.
        amplitude_2h: 2-halo ``ExpPL`` amplitude ``A_2h`` at ``r = r_0``.
        amplitude_1h: 1-halo Plummer core amplitude ``A_1h >= 0``.
        r_1h_hiMpc: 1-halo Plummer core radius ``r_1h`` in h^-1 Mpc.
        gamma: 2-halo power-law slope ``0 < gamma < 3``.
        r_0_hiMpc: 2-halo pivot separation ``r_0`` in h^-1 Mpc (default ``10.0``).
        r_cut_hiMpc: Large-scale exponential cutoff ``r_cut`` in h^-1 Mpc
            (default ``60.0``).
        cluster_amplitude_2h: Optional separate 2-halo amplitude for direct
            ``xi_{c lambda}^{2h}`` evaluation. Defaults to ``amplitude_2h``.
        los_window: Unified line-of-sight pair window ``[w_z * w_z](pi)``.
        cosmology_note: Metadata note confirming zero cosmology dependence.
    """

    model_config = _STRICT_MODEL_CFG

    mode: Literal["cosmology_free_twocomp"] = "cosmology_free_twocomp"
    amplitude_2h: float = Field(gt=0.0)
    amplitude_1h: float = Field(default=0.0, ge=0.0)
    r_1h_hiMpc: float = Field(default=0.5, gt=0.0)
    gamma: float = Field(default=1.60, gt=0.0, lt=3.0)
    r_0_hiMpc: float = Field(default=10.0, gt=0.0)
    r_cut_hiMpc: float = Field(default=60.0, gt=0.0)
    cluster_amplitude_2h: float | None = Field(default=None, gt=0.0)
    los_window: LineOfSightWindowConfig = Field(default_factory=LineOfSightWindowConfig)
    cosmology_note: str = Field(
        default=(
            "Cosmology-free empirical TwoComp (Plummer 1-halo + ExpPL 2-halo) "
            "3D correlation; zero dependence on halo mass function, halo bias, "
            "or matter power spectrum."
        )
    )


SpatialCorrelationModelConfig = Annotated[
    CosmologyDependentCorrelationConfig
    | ExpPLCorrelationConfig
    | TwoCompEmpiricalCorrelationConfig,
    Field(discriminator="mode"),
]


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeanSightlineRichnessResult:
    """Predicted mean correlated sightline richness ``mu_2h`` and metadata.

    Attributes:
        mu_2h: Predicted mean 2-halo sightline richness ``mu_2h``.
        lambda_rnd: Uncorrelated random-sightline richness ``lambda_rnd``.
        xi_cluster_lambda_0: Zero-separation cluster-richness excess
            ``xi_{c lambda}^{2h}(0, 0)`` (or cavity-corrected ``delta_{lambda,2h}(0)``).
        R_excl_hiMpc: Comoving virial exclusion radius used in h^-1 Mpc.
        transfer_ratio: Geometric inward transfer ratio
            ``xi^{W,ex}(0) / xi^{W,ex}(R_ring)`` when outer-ring transfer is
            used, else ``None``.
        I_ex_0: Window-averaged excluded-sphere fraction at ``R = 0``.
        I_ex_ring: Window-averaged excluded-sphere fraction on the outer ring
            when outer-ring transfer is used, else ``None``.
        mode: Correlation backend mode tag.
        cosmology_note: Explicit metadata note on fiducial-cosmology vs.
            cosmology-free evaluation.
    """

    mu_2h: float
    lambda_rnd: float
    xi_cluster_lambda_0: float
    R_excl_hiMpc: float
    transfer_ratio: float | None
    I_ex_0: float
    I_ex_ring: float | None
    mode: str
    cosmology_note: str


@dataclass(frozen=True)
class RichnessBiasFitResult:
    """Joint or single-observable fit result for the shared richness bias ``b_bar_lambda``.

    Attributes:
        b_bar_lambda: Best-fit shared richness-weighted bias ``b_bar_lambda > 0``.
        b_bar_lambda_err: Gauss-Newton 1-sigma uncertainty on ``b_bar_lambda``.
        chi2: Minimum weighted chi-squared statistic.
        ndof: Degrees of freedom (total data points minus 1).
        used_xi_lambda_lambda: True if ``xi_{lambda lambda}`` data entered the fit.
        used_xi_cluster_lambda: True if ``xi_{c lambda}`` data entered the fit.
        bias_config: Ready-to-use ``MeasuredRichnessBiasConfig`` populated with
            the fitted value and uncertainty.
        cosmology_note: Explicit fiducial-cosmology metadata note.
    """

    b_bar_lambda: float
    b_bar_lambda_err: float
    chi2: float
    ndof: int
    used_xi_lambda_lambda: bool
    used_xi_cluster_lambda: bool
    bias_config: MeasuredRichnessBiasConfig
    cosmology_note: str


# ---------------------------------------------------------------------------
# Line-of-sight windows & helper evaluators
# ---------------------------------------------------------------------------


def _evaluate_gaussian_mixture(
    pi_hiMpc: FloatArray | float,
    components: tuple[tuple[float, float], ...],
) -> FloatArray:
    pi_arr = np.asarray(pi_hiMpc, dtype=np.float64)
    out = np.zeros(pi_arr.shape, dtype=np.float64)
    for weight, sigma in components:
        if weight > 0.0:
            inv_s = 1.0 / sigma
            out = out + weight * (_INV_SQRT_2PI * inv_s) * np.exp(-0.5 * (pi_arr * inv_s) ** 2)
    return out


def evaluate_los_pair_window(
    pi_hiMpc: FloatArray | float,
    window_cfg: LineOfSightWindowConfig,
) -> FloatArray:
    """Evaluate the normalized line-of-sight pair window ``[w_z * w_z](pi)``.

    Args:
        pi_hiMpc: Line-of-sight comoving separation ``pi`` in h^-1 Mpc.
        window_cfg: Line-of-sight window configuration (``gaussian`` or
            ``two_gaussian``).

    Returns:
        Normalized pair window density in ``h Mpc^-1`` matching the shape of
        ``pi_hiMpc``.
    """
    return _evaluate_gaussian_mixture(pi_hiMpc, window_cfg.components(single_sightline=False))


def evaluate_los_single_window(
    pi_hiMpc: FloatArray | float,
    window_cfg: LineOfSightWindowConfig,
) -> FloatArray:
    """Evaluate the normalized single-sightline line-of-sight window ``w_z(pi)``.

    Evaluates the fundamental single-sightline mixture parameterized by
    ``window_cfg`` directly; its exact analytic self-convolution is returned by
    ``evaluate_los_pair_window``.

    Args:
        pi_hiMpc: Line-of-sight comoving offset ``pi`` in h^-1 Mpc.
        window_cfg: Line-of-sight window configuration.

    Returns:
        Normalized single-sightline window density in ``h Mpc^-1``.
    """
    return _evaluate_gaussian_mixture(pi_hiMpc, window_cfg.components(single_sightline=True))


def evaluate_richness_bias(
    z_eff: FloatArray | float,
    bias_cfg: RichnessBiasConfig,
) -> FloatArray:
    """Evaluate the shared richness bias ``b_bar_lambda(z)`` from ``RichnessBiasConfig``."""
    return bias_cfg.evaluate(z_eff)


def comoving_virial_exclusion_radius_hiMpc(
    lambda_1h: FloatArray | float,
    *,
    r_ex_20_hiMpc: float = 1.20,
    slope: float = 0.38,
) -> FloatArray:
    """Cosmology-free comoving virial exclusion radius ``R_ex(lambda_1h)`` in h^-1 Mpc.

    Follows ``R_ex(lambda_1h) = r_ex_20 * (lambda_1h / 20)^slope``, matching
    comoving ``~0.95 * R_200m`` independently of redshift without assuming a
    cosmology or mass-richness relation.
    """
    l1 = np.maximum(np.asarray(lambda_1h, dtype=np.float64), 1.0)
    return np.asarray(r_ex_20_hiMpc * np.power(l1 / 20.0, slope), dtype=np.float64)


def evaluate_xi_3d_hiMpc(
    r_hiMpc: FloatArray | float,
    z_eff: float,
    model_cfg: SpatialCorrelationModelConfig,
    *,
    component: Literal["two_halo", "one_halo", "total"] = "two_halo",
    cosmo_bundle: CosmologyBundle | None = None,
) -> FloatArray:
    """Evaluate the 3D correlation function ``xi(r)`` in comoving h^-1 Mpc.

    Note:
        For ``CosmologyDependentCorrelationConfig``, this evaluates the
        unbiased matter correlation ``xi_mm(r, z)`` via ``CLensPy`` in the
        configured fiducial cosmology (richness/halo bias factors are applied
        in ``evaluate_xi_lambda_lambda_lss`` and ``evaluate_xi_cluster_lambda_2h``).
        For ``ExpPLCorrelationConfig`` and ``TwoCompEmpiricalCorrelationConfig``,
        zero ``CLensPy`` calls are made.

    Args:
        r_hiMpc: 3D comoving separation ``r`` in h^-1 Mpc.
        z_eff: Effective redshift (used only in cosmology-dependent mode).
        model_cfg: Swappable 3D correlation configuration.
        component: ``"two_halo"`` (default), ``"one_halo"``, or ``"total"``.
        cosmo_bundle: Optional pre-built ``CosmologyBundle`` for
            cosmology-dependent mode (ignored in cosmology-free modes).

    Returns:
        Dimensionless 3D correlation values matching the shape of ``r_hiMpc``.
    """
    r_arr = np.asarray(r_hiMpc, dtype=np.float64)
    r_safe = np.maximum(r_arr, 1.0e-8)

    if isinstance(model_cfg, CosmologyDependentCorrelationConfig):
        if component == "one_halo":
            return np.zeros(r_arr.shape, dtype=np.float64)
        bundle = model_cfg.resolve_cosmology_bundle(cosmo_bundle)
        return bundle.xi_mm_3d_hiMpc(r_safe, z_eff, power_spectrum=model_cfg.power_spectrum)

    if isinstance(model_cfg, ExpPLCorrelationConfig):
        if component == "one_halo":
            return np.zeros(r_arr.shape, dtype=np.float64)
        return np.asarray(
            model_cfg.amplitude
            * np.power(r_safe / model_cfg.r_0_hiMpc, -model_cfg.gamma)
            * np.exp(-r_safe / model_cfg.r_cut_hiMpc),
            dtype=np.float64,
        )

    if isinstance(model_cfg, TwoCompEmpiricalCorrelationConfig):
        xi_1h = np.asarray(
            model_cfg.amplitude_1h
            * np.power(1.0 + (r_safe / model_cfg.r_1h_hiMpc) ** 2, -1.5),
            dtype=np.float64,
        )
        xi_2h = np.asarray(
            model_cfg.amplitude_2h
            * np.power(r_safe / model_cfg.r_0_hiMpc, -model_cfg.gamma)
            * np.exp(-r_safe / model_cfg.r_cut_hiMpc),
            dtype=np.float64,
        )
        if component == "one_halo":
            return xi_1h
        if component == "two_halo":
            return xi_2h
        return xi_1h + xi_2h

    raise TypeError(f"Unsupported correlation model config: {type(model_cfg).__name__}")


# ---------------------------------------------------------------------------
# Geometric quadrature operators (exact exclusion boundaries, vectorized)
# ---------------------------------------------------------------------------


def _build_positive_pi_quadrature(
    pi_max_hiMpc: float,
    R_ap_hiMpc: float,
    R_excl_hiMpc: float,
    n_pi: int,
) -> tuple[FloatArray, FloatArray]:
    """Sinh-stretched Gauss-Legendre nodes on ``pi' in [0, pi_max]``.

    Splits cleanly at ``pi' = R_excl`` whenever ``R_excl > 0`` so the 3D
    spherical exclusion boundary falls exactly on a quadrature panel edge.
    """
    if R_excl_hiMpc > 0.0 and R_excl_hiMpc < pi_max_hiMpc:
        n_in = max(n_pi // 3, 12)
        n_out = max(n_pi - n_in, 16)
        x1, w1 = np.polynomial.legendre.leggauss(n_in)
        pi_in = 0.5 * R_excl_hiMpc * (x1 + 1.0)
        dpi_in = 0.5 * R_excl_hiMpc * w1

        x2, w2 = np.polynomial.legendre.leggauss(n_out)
        s_scale = max(0.30 * R_ap_hiMpc, 0.20)
        t_max = math.asinh((pi_max_hiMpc - R_excl_hiMpc) / s_scale)
        t_out = 0.5 * t_max * (x2 + 1.0)
        pi_out = R_excl_hiMpc + s_scale * np.sinh(t_out)
        dpi_out = 0.5 * t_max * w2 * s_scale * np.cosh(t_out)
        return np.concatenate([pi_in, pi_out]), np.concatenate([dpi_in, dpi_out])

    xg, wg = np.polynomial.legendre.leggauss(max(n_pi, 16))
    u = 0.5 * (xg + 1.0)
    wu = 0.5 * wg
    s0 = max(0.05 * R_ap_hiMpc, 0.02)
    t_max = math.asinh(pi_max_hiMpc / s0)
    t_val = t_max * (u * u)
    pi_nodes = s0 * np.sinh(t_val)
    dpi_nodes = wu * (2.0 * t_max * u) * s0 * np.cosh(t_val)
    return pi_nodes, dpi_nodes


def _circle_circle_overlap_area(
    r1: float,
    r2: FloatArray,
    sep: float,
) -> FloatArray:
    """Exact intersection area of discs of radii ``r1`` and ``r2`` at separation ``sep``."""
    r2_pos = np.maximum(r2, 0.0)
    d = float(sep)
    no_overlap = (r2_pos <= 0.0) | (d >= r1 + r2_pos)
    contained = d <= np.abs(r1 - r2_pos)

    d_safe = max(d, 1.0e-12)
    r2_safe = np.maximum(r2_pos, 1.0e-12)
    c1 = np.clip((d_safe * d_safe + r1 * r1 - r2_safe * r2_safe) / (2.0 * d_safe * r1), -1.0, 1.0)
    c2 = np.clip((d_safe * d_safe + r2_safe * r2_safe - r1 * r1) / (2.0 * d_safe * r2_safe), -1.0, 1.0)
    rad = np.maximum(
        (-d_safe + r1 + r2_safe)
        * (d_safe + r1 - r2_safe)
        * (d_safe - r1 + r2_safe)
        * (d_safe + r1 + r2_safe),
        0.0,
    )
    partial = (r1 * r1) * np.arccos(c1) + (r2_safe * r2_safe) * np.arccos(c2) - 0.5 * np.sqrt(rad)
    full_small = math.pi * (np.minimum(r1, r2_pos) ** 2)
    return np.where(no_overlap, 0.0, np.where(contained, full_small, partial))


def evaluate_excluded_sphere_fraction(
    R_hiMpc: FloatArray | float,
    pi_hiMpc: FloatArray | float,
    R_ap_hiMpc: float,
    R_excl_hiMpc: float,
    los_window: LineOfSightWindowConfig,
    *,
    n_pi: int = 48,
) -> FloatArray:
    """Window-averaged excluded-sphere fraction ``I_ex(R, pi; R_excl)``.

    Evaluates ``[W_lambda * w_z * Theta(R_excl - r)](R, pi)`` analytically in
    transverse area via exact circle-circle intersection integrated over
    ``pi' in [-R_excl, R_excl]``.

    Args:
        R_hiMpc: Transverse separation ``R`` in h^-1 Mpc.
        pi_hiMpc: Line-of-sight separation ``pi`` in h^-1 Mpc.
        R_ap_hiMpc: Comoving aperture radius ``R_ap`` in h^-1 Mpc.
        R_excl_hiMpc: Comoving spherical exclusion radius ``R_excl`` in h^-1 Mpc.
        los_window: Line-of-sight window configuration.
        n_pi: Gauss-Legendre order along ``pi' in [0, R_excl]``.

    Returns:
        Dimensionless excluded-sphere fraction in ``[0, 1]`` matching the
        broadcast shape of ``(R_hiMpc, pi_hiMpc)``.
    """
    R_b, pi_b = np.broadcast_arrays(
        np.asarray(R_hiMpc, dtype=np.float64),
        np.asarray(pi_hiMpc, dtype=np.float64),
    )
    if R_ap_hiMpc <= 0.0:
        raise ValueError("R_ap_hiMpc must be strictly positive.")
    if R_excl_hiMpc <= 0.0:
        return np.zeros(R_b.shape, dtype=np.float64)

    xg, wg = np.polynomial.legendre.leggauss(max(n_pi, 16))
    pi_p = 0.5 * R_excl_hiMpc * (xg + 1.0)
    dpi_p = 0.5 * R_excl_hiMpc * wg
    r_sphere_perp = np.sqrt(np.maximum(R_excl_hiMpc * R_excl_hiMpc - pi_p * pi_p, 0.0))
    inv_disc_area = 1.0 / (math.pi * R_ap_hiMpc * R_ap_hiMpc)

    R_flat = R_b.ravel()
    pi_flat = np.abs(pi_b.ravel())
    out = np.empty(R_flat.size, dtype=np.float64)

    unique_R, inv_idx = np.unique(R_flat, return_inverse=True)
    frac_by_R = np.empty((unique_R.size, pi_p.size), dtype=np.float64)
    for idx_r, r_val in enumerate(unique_R):
        frac_by_R[idx_r] = _circle_circle_overlap_area(R_ap_hiMpc, r_sphere_perp, float(r_val)) * inv_disc_area

    w_plus = evaluate_los_single_window(pi_p[None, :] - pi_flat[:, None], los_window)
    w_minus = evaluate_los_single_window(pi_p[None, :] + pi_flat[:, None], los_window)
    w_folded = (w_plus + w_minus) * dpi_p[None, :]
    out[:] = np.sum(frac_by_R[inv_idx] * w_folded, axis=1)
    return np.clip(out.reshape(R_b.shape), 0.0, 1.0)


def _single_disc_transverse_convolution(
    R_val: float,
    pi_nodes: FloatArray,
    R_ap_hiMpc: float,
    R_excl_hiMpc: float,
    xi_fn: Callable[[FloatArray], FloatArray],
    *,
    n_r: int = 32,
) -> FloatArray:
    """Evaluate ``[W_lambda * (xi * Theta(r - R_excl))](R_val, pi_nodes)`` via exact 1D arc PDF."""
    xg, wg = np.polynomial.legendre.leggauss(max(n_r, 16))
    s = 0.5 * (xg + 1.0)
    ws = 0.5 * wg
    r_excl_perp = np.sqrt(np.maximum(R_excl_hiMpc * R_excl_hiMpc - pi_nodes * pi_nodes, 0.0))
    inv_r2 = 1.0 / (R_ap_hiMpc * R_ap_hiMpc)

    def _integrate_segment(
        lo: FloatArray,
        hi: FloatArray,
        *,
        full_circle: bool,
        stretch_power: int,
    ) -> FloatArray:
        valid = hi > lo + 1.0e-12
        span = np.where(valid, hi - lo, 0.0)[:, None]
        if not full_circle:
            # Cosine endpoint clustering cancels the sqrt endpoint singularity of arccos at R +/- R_ap.
            theta = math.pi * s[None, :]
            mid = 0.5 * (lo + hi)[:, None]
            half = 0.5 * span
            r_grid = mid - half * np.cos(theta)
            dr_grid = half * (math.pi * np.sin(theta)) * ws[None, :]
        elif stretch_power == 1:
            r_grid = lo[:, None] + span * s[None, :]
            dr_grid = span * ws[None, :]
        else:
            r_grid = lo[:, None] + span * (s[None, :] ** stretch_power)
            dr_grid = span * (stretch_power * (s[None, :] ** (stretch_power - 1)) * ws[None, :])

        if full_circle:
            pdf = 2.0 * r_grid * inv_r2
        else:
            denom = np.maximum(2.0 * r_grid * max(R_val, 1.0e-12), 1.0e-12)
            cos_th = np.clip((r_grid * r_grid + R_val * R_val - R_ap_hiMpc * R_ap_hiMpc) / denom, -1.0, 1.0)
            pdf = (2.0 * r_grid * inv_r2 / math.pi) * np.arccos(cos_th)

        r_3d = np.hypot(r_grid, pi_nodes[:, None])
        xi_vals = xi_fn(r_3d)
        seg = np.sum(pdf * xi_vals * dr_grid, axis=1)
        return np.where(valid, seg, 0.0)

    if R_val <= 1.0e-12:
        lo = r_excl_perp
        hi = np.full_like(pi_nodes, R_ap_hiMpc)
        return _integrate_segment(lo, hi, full_circle=True, stretch_power=3 if R_excl_hiMpc == 0.0 else 2)

    if R_val < R_ap_hiMpc:
        r_split = R_ap_hiMpc - R_val
        seg_inner = _integrate_segment(
            r_excl_perp,
            np.full_like(pi_nodes, r_split),
            full_circle=True,
            stretch_power=3 if R_excl_hiMpc == 0.0 else 2,
        )
        seg_outer = _integrate_segment(
            np.maximum(r_excl_perp, r_split),
            np.full_like(pi_nodes, R_ap_hiMpc + R_val),
            full_circle=False,
            stretch_power=1,
        )
        return seg_inner + seg_outer

    r_lo = np.maximum(r_excl_perp, R_val - R_ap_hiMpc)
    r_hi = np.full_like(pi_nodes, R_val + R_ap_hiMpc)
    return _integrate_segment(r_lo, r_hi, full_circle=False, stretch_power=1)


def _double_disc_transverse_convolution(
    R_val: float,
    pi_nodes: FloatArray,
    R_ap_hiMpc: float,
    R_excl_hiMpc: float,
    xi_fn: Callable[[FloatArray], FloatArray],
    *,
    n_u: int = 24,
    n_phi: int = 24,
) -> FloatArray:
    """Evaluate ``[W_lambda * W_lambda * (xi * Theta(r - R_excl))](R_val, pi_nodes)``.

    Uses the exact analytic two-disc overlap radial density in ``u in [0, 2 R_ap]``
    and maps the azimuthal integral strictly onto the non-excluded arc
    ``phi in [0, phi_max]`` so the 3D sphere boundary ``r = R_excl`` introduces
    zero step-function quadrature error.
    """
    xg_u, wg_u = np.polynomial.legendre.leggauss(max(n_u, 16))
    su = 0.5 * (xg_u + 1.0)
    wsu = 0.5 * wg_u
    u_cap = 2.0 * R_ap_hiMpc
    inv_r2 = 1.0 / (R_ap_hiMpc * R_ap_hiMpc)

    if R_val <= 1.0e-12:
        u_min = np.sqrt(np.maximum(R_excl_hiMpc * R_excl_hiMpc - pi_nodes * pi_nodes, 0.0))
        valid = u_min < u_cap
        span = np.where(valid, u_cap - u_min, 0.0)[:, None]
        p_u = 3 if R_excl_hiMpc == 0.0 else 2
        u_grid = u_min[:, None] + span * (su[None, :] ** p_u)
        du_grid = span * (p_u * (su[None, :] ** (p_u - 1)) * wsu[None, :])
        t_grid = np.clip(u_grid / u_cap, 0.0, 1.0)
        p_ww = (4.0 * u_grid * inv_r2 / math.pi) * (
            np.arccos(t_grid) - t_grid * np.sqrt(np.maximum(1.0 - t_grid * t_grid, 0.0))
        )
        r_3d = np.hypot(u_grid, pi_nodes[:, None])
        xi_vals = xi_fn(r_3d)
        res = np.sum(p_ww * xi_vals * du_grid, axis=1)
        return np.where(valid, res, 0.0)

    # General R > 0: u in [0, 2 R_ap], exact non-excluded azimuthal arc phi in [0, phi_max]
    u_nodes = u_cap * (su * su)
    du_nodes = u_cap * (2.0 * su * wsu)
    t_u = np.clip(u_nodes / u_cap, 0.0, 1.0)
    p_ww = (4.0 * u_nodes * inv_r2 / math.pi) * (
        np.arccos(t_u) - t_u * np.sqrt(np.maximum(1.0 - t_u * t_u, 0.0))
    )
    w_u = p_ww * du_nodes  # (n_u,)

    xg_p, wg_p = np.polynomial.legendre.leggauss(max(n_phi, 12))
    sp = 0.5 * (xg_p + 1.0)
    wsp = 0.5 * wg_p

    # Shape (n_pi, n_u)
    r_excl_sq = R_excl_hiMpc * R_excl_hiMpc
    denom = np.maximum(2.0 * R_val * u_nodes[None, :], 1.0e-12)
    cos_min = (r_excl_sq - pi_nodes[:, None] ** 2 - R_val * R_val - u_nodes[None, :] ** 2) / denom
    phi_max = np.arccos(np.clip(cos_min, -1.0, 1.0))  # (n_pi, n_u)

    # Shape (n_pi, n_u, n_phi)
    phi_grid = phi_max[:, :, None] * sp[None, None, :]
    dphi_frac = (phi_max[:, :, None] / math.pi) * wsp[None, None, :]
    r_perp_sq = np.maximum(
        R_val * R_val + u_nodes[None, :, None] ** 2 + 2.0 * R_val * u_nodes[None, :, None] * np.cos(phi_grid),
        0.0,
    )
    r_3d = np.sqrt(r_perp_sq + pi_nodes[:, None, None] ** 2)
    xi_vals = xi_fn(r_3d)
    # Zero out completely excluded (pi, u) cells where phi_max == 0
    phi_avg = np.where(phi_max > 0.0, np.sum(xi_vals * dphi_frac, axis=2), 0.0)
    return np.sum(phi_avg * w_u[None, :], axis=1)


# ---------------------------------------------------------------------------
# Public observable evaluators: xi_{lambda lambda}, xi_{c lambda}, mu_2h, fit
# ---------------------------------------------------------------------------


@timed
def evaluate_xi_lambda_lambda_lss(
    R_hiMpc: FloatArray | float,
    pi_hiMpc: FloatArray | float,
    R_ap_hiMpc: float,
    z_eff: float,
    model_cfg: SpatialCorrelationModelConfig,
    *,
    R_excl_hiMpc: float | None = None,
    component: Literal["two_halo", "total"] = "two_halo",
    cosmo_bundle: CosmologyBundle | None = None,
    n_pi: int = 48,
    n_u: int = 24,
    n_phi: int = 24,
) -> FloatArray:
    """Evaluate double-window richness auto-correlation ``xi_{lambda lambda}^{lss}(R, pi)``.

    Computes ``[W_lambda * W_lambda * (w_z * w_z) * xi](R, pi)`` using the
    configured 3D correlation backend:

    - ``CosmologyDependentCorrelationConfig``: evaluates
      ``b_bar_lambda(z)^2 * xi_{mm}^{WW,ex}(R, pi)`` via ``CLensPy`` in the
      configured fiducial cosmology, defaulting to physical two-halo exclusion
      ``R_excl = 2 * R_200m(exclusion_mass_hiMsun)`` unless overridden.
    - ``ExpPLCorrelationConfig``: evaluates ``[W_lambda * W_lambda * xi_lss]``
      with zero cosmology dependence and default ``R_excl = 0``.
    - ``TwoCompEmpiricalCorrelationConfig``: isolates the pure 2-halo ``ExpPL``
      tail by default (``component="two_halo"``) for ``xi_{lambda lambda}^{lss}(0, 0)``,
      or includes the Plummer 1-halo core when ``component="total"``, with zero
      cosmology dependence.

    Args:
        R_hiMpc: Transverse comoving separation ``R`` in h^-1 Mpc.
        pi_hiMpc: Line-of-sight comoving separation ``pi`` in h^-1 Mpc.
        R_ap_hiMpc: Comoving aperture radius ``R_ap`` in h^-1 Mpc.
        z_eff: Effective redshift.
        model_cfg: Swappable 3D correlation backend configuration.
        R_excl_hiMpc: Optional explicit comoving spherical exclusion radius in
            h^-1 Mpc (pass ``0.0`` to disable exclusion).
        component: ``"two_halo"`` (default) or ``"total"`` (includes Plummer
            1-halo core for ``TwoCompEmpiricalCorrelationConfig``).
        cosmo_bundle: Optional pre-built ``CosmologyBundle`` (used only in
            cosmology-dependent mode).
        n_pi: Quadrature order along ``pi' >= 0``.
        n_u: Radial quadrature order on ``u in [0, 2 R_ap]``.
        n_phi: Azimuthal quadrature order for ``R > 0``.

    Returns:
        Dimensionless ``xi_{lambda lambda}^{lss}(R, pi)`` matching the broadcast
        shape of ``(R_hiMpc, pi_hiMpc)``.
    """
    if R_ap_hiMpc <= 0.0:
        raise ValueError("R_ap_hiMpc must be strictly positive.")

    R_b, pi_b = np.broadcast_arrays(
        np.asarray(R_hiMpc, dtype=np.float64),
        np.asarray(pi_hiMpc, dtype=np.float64),
    )
    if np.any(R_b < 0.0):
        raise ValueError("R_hiMpc must be non-negative.")

    if isinstance(model_cfg, CosmologyDependentCorrelationConfig):
        bundle = model_cfg.resolve_cosmology_bundle(cosmo_bundle)
        r_excl = (
            float(R_excl_hiMpc)
            if R_excl_hiMpc is not None
            else float(2.0 * bundle.r200m_comoving_hiMpc(model_cfg.exclusion_mass_hiMsun))
        )
        b_lam = float(model_cfg.richness_bias.evaluate(z_eff))
        prefactor = b_lam * b_lam

        def xi_fn(r_arr: FloatArray) -> FloatArray:
            return bundle.xi_mm_3d_hiMpc(r_arr, z_eff, power_spectrum=model_cfg.power_spectrum)

    else:
        r_excl = 0.0 if R_excl_hiMpc is None else float(R_excl_hiMpc)
        prefactor = 1.0

        def xi_fn(r_arr: FloatArray) -> FloatArray:
            return evaluate_xi_3d_hiMpc(r_arr, z_eff, model_cfg, component=component)

    if r_excl < 0.0:
        raise ValueError("R_excl_hiMpc must be non-negative.")

    R_flat = R_b.ravel()
    pi_flat = np.abs(pi_b.ravel())
    sig_max = model_cfg.los_window.max_sigma_hiMpc(single_sightline=False)
    pi_max = float(np.max(pi_flat)) + 6.5 * sig_max
    pi_nodes, dpi_nodes = _build_positive_pi_quadrature(pi_max, R_ap_hiMpc, r_excl, n_pi)

    unique_R, inv_idx = np.unique(R_flat, return_inverse=True)
    xi_perp_by_R = np.empty((unique_R.size, pi_nodes.size), dtype=np.float64)
    for idx_r, r_val in enumerate(unique_R):
        xi_perp_by_R[idx_r] = _double_disc_transverse_convolution(
            float(r_val),
            pi_nodes,
            R_ap_hiMpc,
            r_excl,
            xi_fn,
            n_u=n_u,
            n_phi=n_phi,
        )

    w_plus = evaluate_los_pair_window(pi_nodes[None, :] - pi_flat[:, None], model_cfg.los_window)
    w_minus = evaluate_los_pair_window(pi_nodes[None, :] + pi_flat[:, None], model_cfg.los_window)
    w_folded = (w_plus + w_minus) * dpi_nodes[None, :]
    out = prefactor * np.sum(xi_perp_by_R[inv_idx] * w_folded, axis=1)
    return out.reshape(R_b.shape)


@timed
def evaluate_xi_cluster_lambda_2h(
    R_hiMpc: FloatArray | float,
    pi_hiMpc: FloatArray | float,
    R_ap_hiMpc: float,
    z_eff: float,
    model_cfg: SpatialCorrelationModelConfig,
    *,
    M_200m_hiMsun: float | None = None,
    host_bias: float | None = None,
    R_excl_hiMpc: float | None = None,
    subtract_exclusion_cavity: bool = False,
    cosmo_bundle: CosmologyBundle | None = None,
    n_pi: int = 48,
    n_r: int = 32,
) -> FloatArray:
    """Evaluate single-window halo-excluded cluster-richness correlation ``xi_{c lambda}^{2h}(R, pi)``.

    Computes ``[W_lambda * w_z * (xi * Theta(r - R_excl))](R, pi)`` (optionally
    subtracting ``I_ex(R, pi; R_excl)`` when ``subtract_exclusion_cavity=True``):

    - ``CosmologyDependentCorrelationConfig``: evaluates
      ``b(M, z) * b_bar_lambda(z) * xi_{mm}^{W,ex}(R, pi)`` via ``CLensPy`` in
      the configured fiducial cosmology, using Tinker (2010) ``b(M_200m, z)``
      (unless ``host_bias`` is passed explicitly) and defaulting ``R_excl`` to
      ``R_200m(M_200m)`` (or ``R_200m(exclusion_mass_hiMsun)`` when only
      ``host_bias`` is given).
    - ``ExpPLCorrelationConfig``: uses ``cluster_amplitude`` (or ``amplitude``)
      with zero cosmology dependence.
    - ``TwoCompEmpiricalCorrelationConfig``: isolates the pure 2-halo ``ExpPL``
      tail using ``cluster_amplitude_2h`` (or ``amplitude_2h``) with zero
      cosmology dependence.

    Args:
        R_hiMpc: Transverse comoving separation ``R`` in h^-1 Mpc.
        pi_hiMpc: Line-of-sight comoving separation ``pi`` in h^-1 Mpc.
        R_ap_hiMpc: Comoving aperture radius ``R_ap`` in h^-1 Mpc.
        z_eff: Effective redshift.
        model_cfg: Swappable 3D correlation backend configuration.
        M_200m_hiMsun: Host halo mass ``M_200m`` in h^-1 Msun (used in
            cosmology-dependent mode for Tinker 2010 bias and default
            ``R_excl = R_200m``; ignored in cosmology-free modes).
        host_bias: Optional explicit host halo bias override ``b_h`` in
            cosmology-dependent mode.
        R_excl_hiMpc: Optional explicit comoving virial exclusion radius in
            h^-1 Mpc (pass ``0.0`` to disable exclusion).
        subtract_exclusion_cavity: If ``True``, subtract the excluded-sphere
            fraction ``I_ex(R, pi; R_excl)`` corresponding to ``xi = -1``
            inside ``r < R_excl``.
        cosmo_bundle: Optional pre-built ``CosmologyBundle`` (cosmology-dependent
            mode only).
        n_pi: Quadrature order along ``pi' >= 0``.
        n_r: Transverse 1D radial quadrature order.

    Returns:
        Dimensionless ``xi_{c lambda}^{2h}(R, pi)`` matching the broadcast shape
        of ``(R_hiMpc, pi_hiMpc)``.

    Raises:
        ValueError: If ``R_ap_hiMpc <= 0``, ``R_hiMpc < 0``, ``R_excl_hiMpc < 0``,
            or both ``M_200m_hiMsun`` and ``host_bias`` are omitted in
            cosmology-dependent mode.
    """
    if R_ap_hiMpc <= 0.0:
        raise ValueError("R_ap_hiMpc must be strictly positive.")

    R_b, pi_b = np.broadcast_arrays(
        np.asarray(R_hiMpc, dtype=np.float64),
        np.asarray(pi_hiMpc, dtype=np.float64),
    )
    if np.any(R_b < 0.0):
        raise ValueError("R_hiMpc must be non-negative.")

    if isinstance(model_cfg, CosmologyDependentCorrelationConfig):
        if M_200m_hiMsun is None and host_bias is None:
            raise ValueError(
                "CosmologyDependentCorrelationConfig requires M_200m_hiMsun or host_bias "
                "to evaluate xi_{c lambda}^{2h}."
            )
        bundle = model_cfg.resolve_cosmology_bundle(cosmo_bundle)
        b_host = (
            float(host_bias)
            if host_bias is not None
            else float(bundle.halo_bias_tinker10(float(M_200m_hiMsun), z_eff))  # type: ignore[arg-type]
        )
        b_lam = float(model_cfg.richness_bias.evaluate(z_eff))
        prefactor = b_host * b_lam
        if R_excl_hiMpc is not None:
            r_excl = float(R_excl_hiMpc)
        elif M_200m_hiMsun is not None:
            r_excl = float(bundle.r200m_comoving_hiMpc(float(M_200m_hiMsun)))
        else:
            r_excl = float(bundle.r200m_comoving_hiMpc(model_cfg.exclusion_mass_hiMsun))

        def xi_fn(r_arr: FloatArray) -> FloatArray:
            return bundle.xi_mm_3d_hiMpc(r_arr, z_eff, power_spectrum=model_cfg.power_spectrum)

    elif isinstance(model_cfg, ExpPLCorrelationConfig):
        r_excl = 0.0 if R_excl_hiMpc is None else float(R_excl_hiMpc)
        amp_scale = (
            1.0
            if model_cfg.cluster_amplitude is None
            else model_cfg.cluster_amplitude / model_cfg.amplitude
        )
        prefactor = amp_scale

        def xi_fn(r_arr: FloatArray) -> FloatArray:
            return evaluate_xi_3d_hiMpc(r_arr, z_eff, model_cfg, component="two_halo")

    elif isinstance(model_cfg, TwoCompEmpiricalCorrelationConfig):
        r_excl = 0.0 if R_excl_hiMpc is None else float(R_excl_hiMpc)
        amp_scale = (
            1.0
            if model_cfg.cluster_amplitude_2h is None
            else model_cfg.cluster_amplitude_2h / model_cfg.amplitude_2h
        )
        prefactor = amp_scale

        def xi_fn(r_arr: FloatArray) -> FloatArray:
            return evaluate_xi_3d_hiMpc(r_arr, z_eff, model_cfg, component="two_halo")

    else:
        raise TypeError(f"Unsupported correlation model config: {type(model_cfg).__name__}")

    if r_excl < 0.0:
        raise ValueError("R_excl_hiMpc must be non-negative.")

    R_flat = R_b.ravel()
    pi_flat = np.abs(pi_b.ravel())
    sig_max = model_cfg.los_window.max_sigma_hiMpc(single_sightline=True)
    pi_max = float(np.max(pi_flat)) + 6.5 * sig_max
    pi_nodes, dpi_nodes = _build_positive_pi_quadrature(pi_max, R_ap_hiMpc, r_excl, n_pi)

    unique_R, inv_idx = np.unique(R_flat, return_inverse=True)
    xi_perp_by_R = np.empty((unique_R.size, pi_nodes.size), dtype=np.float64)
    for idx_r, r_val in enumerate(unique_R):
        xi_perp_by_R[idx_r] = _single_disc_transverse_convolution(
            float(r_val),
            pi_nodes,
            R_ap_hiMpc,
            r_excl,
            xi_fn,
            n_r=n_r,
        )

    w_plus = evaluate_los_single_window(pi_nodes[None, :] - pi_flat[:, None], model_cfg.los_window)
    w_minus = evaluate_los_single_window(pi_nodes[None, :] + pi_flat[:, None], model_cfg.los_window)
    w_folded = (w_plus + w_minus) * dpi_nodes[None, :]
    out = prefactor * np.sum(xi_perp_by_R[inv_idx] * w_folded, axis=1)
    result = out.reshape(R_b.shape)

    if subtract_exclusion_cavity and r_excl > 0.0:
        i_ex = evaluate_excluded_sphere_fraction(
            R_b, pi_b, R_ap_hiMpc, r_excl, model_cfg.los_window, n_pi=n_pi
        )
        result = result - i_ex
    return result


def _area_average_annulus(
    R_lo_hiMpc: float,
    R_hi_hiMpc: float,
    eval_fn: Callable[[FloatArray], FloatArray],
    *,
    n_ann: int = 12,
) -> float:
    """Area-weighted radial average ``(2 / (R_hi^2 - R_lo^2)) * int R f(R) dR``."""
    if R_hi_hiMpc <= R_lo_hiMpc or R_lo_hiMpc < 0.0:
        raise ValueError("Annulus bounds must satisfy 0 <= R_lo < R_hi.")
    xg, wg = np.polynomial.legendre.leggauss(n_ann)
    r_nodes = 0.5 * (R_hi_hiMpc - R_lo_hiMpc) * xg + 0.5 * (R_hi_hiMpc + R_lo_hiMpc)
    dr_nodes = 0.5 * (R_hi_hiMpc - R_lo_hiMpc) * wg
    vals = eval_fn(r_nodes)
    norm = 0.5 * (R_hi_hiMpc * R_hi_hiMpc - R_lo_hiMpc * R_lo_hiMpc)
    return float(np.sum(r_nodes * vals * dr_nodes) / norm)


@timed
def predict_mean_sightline_richness(
    lambda_rnd: float,
    R_cut_hiMpc: float,
    z_eff: float,
    model_cfg: SpatialCorrelationModelConfig,
    *,
    M_200m_hiMsun: float | None = None,
    host_bias: float | None = None,
    R_excl_hiMpc: float | None = None,
    xi_ring_obs: float | None = None,
    R_ring_hiMpc: float | tuple[float, float] | None = None,
    include_exclusion_cavity: bool = False,
    cosmo_bundle: CosmologyBundle | None = None,
) -> MeanSightlineRichnessResult:
    """Predict mean correlated sightline richness ``mu_2h`` around a host halo.

    Supports three unified pathways sharing the same 3D correlation backend:

    1. **Outer-ring inward transfer** (when both ``xi_ring_obs`` and
       ``R_ring_hiMpc`` are provided — recommended cosmology-free path on
       ``[2, 3] R_lambda``): maps the member-free outer-ring excess inward via
       the geometric ratio ``xi^{W,ex}(0; R_ex) / xi^{W,ex}(R_ring; R_ex)``
       (area-averaged over ``(R_lo, R_hi)`` when a tuple is passed).
    2. **Cosmology-dependent halo model**: evaluates
       ``mu_2h = lambda_rnd * [1 + b(M, z) * b_bar_lambda(z) * xi_{mm}^{W,ex}(0, 0)]``
       via ``CLensPy`` in the configured fiducial cosmology.
    3. **Direct cosmology-free prediction**: evaluates
       ``mu_2h = lambda_rnd * [1 + xi_{c lambda}^{2h}(0, 0)]`` directly from
       ``ExpPL`` or ``TwoComp``.

    Args:
        lambda_rnd: Uncorrelated random-sightline richness ``lambda_rnd >= 0``.
        R_cut_hiMpc: Fixed threshold comoving aperture radius ``R_cut`` in h^-1 Mpc.
        z_eff: Effective redshift.
        model_cfg: Swappable 3D correlation backend configuration.
        M_200m_hiMsun: Host halo mass in h^-1 Msun (cosmology-dependent mode).
        host_bias: Optional explicit host bias override (cosmology-dependent mode).
        R_excl_hiMpc: Optional explicit virial exclusion radius in h^-1 Mpc.
        xi_ring_obs: Optional observed outer-ring cluster-richness excess
            ``xi_{c lambda}(R_ring)`` for geometric inward transfer.
        R_ring_hiMpc: Outer ring radius (float) or annulus ``(R_lo, R_hi)`` in
            h^-1 Mpc for inward transfer.
        include_exclusion_cavity: If ``True``, account for the ``-1`` excluded
            cavity via ``I_ex(0)`` (and ``I_ex(R_ring)`` for ring transfer).
        cosmo_bundle: Optional pre-built ``CosmologyBundle`` (cosmology-dependent
            mode only).

    Returns:
        ``MeanSightlineRichnessResult`` containing ``mu_2h`` and provenance
        metadata (including ``cosmology_note``).
    """
    if lambda_rnd < 0.0:
        raise ValueError("lambda_rnd must be non-negative.")
    if R_cut_hiMpc <= 0.0:
        raise ValueError("R_cut_hiMpc must be strictly positive.")
    if (xi_ring_obs is None) != (R_ring_hiMpc is None):
        raise ValueError("xi_ring_obs and R_ring_hiMpc must either both be provided or both be None.")

    # Determine effective R_excl for metadata and I_ex evaluation.
    if isinstance(model_cfg, CosmologyDependentCorrelationConfig):
        bundle = model_cfg.resolve_cosmology_bundle(cosmo_bundle)
        if R_excl_hiMpc is not None:
            r_excl = float(R_excl_hiMpc)
        elif M_200m_hiMsun is not None:
            r_excl = float(bundle.r200m_comoving_hiMpc(float(M_200m_hiMsun)))
        else:
            r_excl = float(bundle.r200m_comoving_hiMpc(model_cfg.exclusion_mass_hiMsun))
    else:
        bundle = None
        r_excl = 0.0 if R_excl_hiMpc is None else float(R_excl_hiMpc)

    i_ex_0 = float(
        evaluate_excluded_sphere_fraction(0.0, 0.0, R_cut_hiMpc, r_excl, model_cfg.los_window)
    )

    if xi_ring_obs is not None and R_ring_hiMpc is not None:
        # Inward transfer: any overall amplitude cancels identically in the ratio.
        hb_for_ratio = (
            1.0
            if (isinstance(model_cfg, CosmologyDependentCorrelationConfig) and M_200m_hiMsun is None and host_bias is None)
            else host_bias
        )
        xi_0_mod = float(
            evaluate_xi_cluster_lambda_2h(
                0.0,
                0.0,
                R_cut_hiMpc,
                z_eff,
                model_cfg,
                M_200m_hiMsun=M_200m_hiMsun,
                host_bias=hb_for_ratio,
                R_excl_hiMpc=r_excl,
                subtract_exclusion_cavity=False,
                cosmo_bundle=bundle,
            )
        )
        if isinstance(R_ring_hiMpc, tuple):
            r_lo, r_hi = float(R_ring_hiMpc[0]), float(R_ring_hiMpc[1])
            xi_ring_mod = _area_average_annulus(
                r_lo,
                r_hi,
                lambda r_arr: evaluate_xi_cluster_lambda_2h(
                    r_arr,
                    0.0,
                    R_cut_hiMpc,
                    z_eff,
                    model_cfg,
                    M_200m_hiMsun=M_200m_hiMsun,
                    host_bias=hb_for_ratio,
                    R_excl_hiMpc=r_excl,
                    subtract_exclusion_cavity=False,
                    cosmo_bundle=bundle,
                ),
            )
            i_ex_ring = _area_average_annulus(
                r_lo,
                r_hi,
                lambda r_arr: evaluate_excluded_sphere_fraction(
                    r_arr, 0.0, R_cut_hiMpc, r_excl, model_cfg.los_window
                ),
            )
        else:
            r_ring_f = float(R_ring_hiMpc)
            xi_ring_mod = float(
                evaluate_xi_cluster_lambda_2h(
                    r_ring_f,
                    0.0,
                    R_cut_hiMpc,
                    z_eff,
                    model_cfg,
                    M_200m_hiMsun=M_200m_hiMsun,
                    host_bias=hb_for_ratio,
                    R_excl_hiMpc=r_excl,
                    subtract_exclusion_cavity=False,
                    cosmo_bundle=bundle,
                )
            )
            i_ex_ring = float(
                evaluate_excluded_sphere_fraction(r_ring_f, 0.0, R_cut_hiMpc, r_excl, model_cfg.los_window)
            )

        if xi_ring_mod <= 0.0:
            raise ValueError("Model xi^{W,ex}(R_ring) must be strictly positive for inward transfer.")
        transfer_ratio = xi_0_mod / xi_ring_mod
        if include_exclusion_cavity:
            xi_cl_0 = transfer_ratio * (float(xi_ring_obs) + i_ex_ring) - i_ex_0
        else:
            xi_cl_0 = transfer_ratio * float(xi_ring_obs)
        mu_2h = max(float(lambda_rnd) * (1.0 + xi_cl_0), 0.0)
        return MeanSightlineRichnessResult(
            mu_2h=mu_2h,
            lambda_rnd=float(lambda_rnd),
            xi_cluster_lambda_0=xi_cl_0,
            R_excl_hiMpc=r_excl,
            transfer_ratio=transfer_ratio,
            I_ex_0=i_ex_0,
            I_ex_ring=i_ex_ring,
            mode=model_cfg.mode,
            cosmology_note=model_cfg.cosmology_note,
        )

    xi_cl_0 = float(
        evaluate_xi_cluster_lambda_2h(
            0.0,
            0.0,
            R_cut_hiMpc,
            z_eff,
            model_cfg,
            M_200m_hiMsun=M_200m_hiMsun,
            host_bias=host_bias,
            R_excl_hiMpc=r_excl,
            subtract_exclusion_cavity=include_exclusion_cavity,
            cosmo_bundle=bundle,
        )
    )
    mu_2h = max(float(lambda_rnd) * (1.0 + xi_cl_0), 0.0)
    return MeanSightlineRichnessResult(
        mu_2h=mu_2h,
        lambda_rnd=float(lambda_rnd),
        xi_cluster_lambda_0=xi_cl_0,
        R_excl_hiMpc=r_excl,
        transfer_ratio=None,
        I_ex_0=i_ex_0,
        I_ex_ring=None,
        mode=model_cfg.mode,
        cosmology_note=model_cfg.cosmology_note,
    )


@timed
def fit_shared_richness_bias_from_correlations(
    *,
    z_eff: float,
    R_ap_hiMpc: float,
    model_cfg: CosmologyDependentCorrelationConfig,
    xi_ll_R_hiMpc: FloatArray | None = None,
    xi_ll_pi_hiMpc: FloatArray | None = None,
    xi_ll_obs: FloatArray | None = None,
    xi_ll_err: FloatArray | None = None,
    xi_cl_R_hiMpc: FloatArray | None = None,
    xi_cl_pi_hiMpc: FloatArray | None = None,
    xi_cl_obs: FloatArray | None = None,
    xi_cl_err: FloatArray | None = None,
    M_200m_hiMsun: float | None = None,
    host_bias: float | None = None,
    R_excl_ll_hiMpc: float | None = None,
    R_excl_cl_hiMpc: float | None = None,
    cosmo_bundle: CosmologyBundle | None = None,
) -> RichnessBiasFitResult:
    """Fit the single shared richness bias ``b_bar_lambda(z)`` to ``xi_ll`` and/or ``xi_cl``.

    Minimizes the exact weighted least-squares objective::

        chi^2(b) = sum_i [(xi_{ll,i} - b^2 * T_{ll,i}) / sigma_{ll,i}]^2
                 + sum_j [(xi_{cl,j} - b   * T_{cl,j}) / sigma_{cl,j}]^2

    where ``T_{ll} = xi_{mm}^{WW,ex}(R, pi)`` and
    ``T_{cl} = b(M, z) * xi_{mm}^{W,ex}(R, pi)`` are evaluated via ``CLensPy``
    in ``model_cfg``'s fiducial cosmology. Global optimality for ``b > 0`` is
    guaranteed by solving the exact cubic stationary equation analytically.

    Args:
        z_eff: Effective redshift.
        R_ap_hiMpc: Comoving aperture radius ``R_ap`` in h^-1 Mpc.
        model_cfg: Cosmology-dependent correlation configuration.
        xi_ll_R_hiMpc: Transverse separations for ``xi_{lambda lambda}`` data.
        xi_ll_pi_hiMpc: Line-of-sight separations for ``xi_{lambda lambda}`` data.
        xi_ll_obs: Observed ``xi_{lambda lambda}`` values.
        xi_ll_err: 1-sigma uncertainties on ``xi_{lambda lambda}``.
        xi_cl_R_hiMpc: Transverse separations for ``xi_{c lambda}`` data.
        xi_cl_pi_hiMpc: Line-of-sight separations for ``xi_{c lambda}`` data.
        xi_cl_obs: Observed ``xi_{c lambda}`` values.
        xi_cl_err: 1-sigma uncertainties on ``xi_{c lambda}``.
        M_200m_hiMsun: Host halo mass in h^-1 Msun (required if ``xi_{c lambda}``
            is supplied without ``host_bias``).
        host_bias: Optional explicit host bias ``b_h`` override.
        R_excl_ll_hiMpc: Optional exclusion radius override for ``xi_{lambda lambda}``.
        R_excl_cl_hiMpc: Optional exclusion radius override for ``xi_{c lambda}``.
        cosmo_bundle: Optional pre-built ``CosmologyBundle``.

    Returns:
        ``RichnessBiasFitResult`` with best-fit ``b_bar_lambda``, uncertainty,
        chi-squared, and a populated ``MeasuredRichnessBiasConfig``.

    Raises:
        ValueError: If neither dataset is supplied, array lengths mismatch,
            uncertainties are non-positive, or the data admit no positive bias.
    """
    has_ll = xi_ll_obs is not None
    has_cl = xi_cl_obs is not None
    if not has_ll and not has_cl:
        raise ValueError("Provide at least one of xi_ll_obs or xi_cl_obs to fit b_bar_lambda.")

    bundle = model_cfg.resolve_cosmology_bundle(cosmo_bundle)
    unit_cfg = model_cfg.model_copy(
        update={"richness_bias": MeasuredRichnessBiasConfig(b_bar_lambda=1.0)}
    )

    a4 = 0.0
    b2 = 0.0
    a2 = 0.0
    b1 = 0.0
    n_pts = 0

    t_ll: FloatArray = np.empty(0, dtype=np.float64)
    y_ll: FloatArray = np.empty(0, dtype=np.float64)
    e_ll: FloatArray = np.empty(0, dtype=np.float64)
    if has_ll:
        if xi_ll_R_hiMpc is None or xi_ll_pi_hiMpc is None or xi_ll_err is None:
            raise ValueError("xi_ll_R_hiMpc, xi_ll_pi_hiMpc, and xi_ll_err are required with xi_ll_obs.")
        r_ll = np.atleast_1d(np.asarray(xi_ll_R_hiMpc, dtype=np.float64))
        p_ll = np.atleast_1d(np.asarray(xi_ll_pi_hiMpc, dtype=np.float64))
        y_ll = np.atleast_1d(np.asarray(xi_ll_obs, dtype=np.float64))
        e_ll = np.atleast_1d(np.asarray(xi_ll_err, dtype=np.float64))
        if not (r_ll.shape == p_ll.shape == y_ll.shape == e_ll.shape) or y_ll.size == 0:
            raise ValueError("xi_ll input arrays must be non-empty and have identical shapes.")
        if np.any(e_ll <= 0.0):
            raise ValueError("xi_ll_err must be strictly positive.")
        t_ll = evaluate_xi_lambda_lambda_lss(
            r_ll,
            p_ll,
            R_ap_hiMpc,
            z_eff,
            unit_cfg,
            R_excl_hiMpc=R_excl_ll_hiMpc,
            cosmo_bundle=bundle,
        )
        inv_var = 1.0 / (e_ll * e_ll)
        a4 = float(np.sum((t_ll * t_ll) * inv_var))
        b2 = float(np.sum((y_ll * t_ll) * inv_var))
        n_pts += int(y_ll.size)

    t_cl: FloatArray = np.empty(0, dtype=np.float64)
    y_cl: FloatArray = np.empty(0, dtype=np.float64)
    e_cl: FloatArray = np.empty(0, dtype=np.float64)
    if has_cl:
        if xi_cl_R_hiMpc is None or xi_cl_pi_hiMpc is None or xi_cl_err is None:
            raise ValueError("xi_cl_R_hiMpc, xi_cl_pi_hiMpc, and xi_cl_err are required with xi_cl_obs.")
        r_cl = np.atleast_1d(np.asarray(xi_cl_R_hiMpc, dtype=np.float64))
        p_cl = np.atleast_1d(np.asarray(xi_cl_pi_hiMpc, dtype=np.float64))
        y_cl = np.atleast_1d(np.asarray(xi_cl_obs, dtype=np.float64))
        e_cl = np.atleast_1d(np.asarray(xi_cl_err, dtype=np.float64))
        if not (r_cl.shape == p_cl.shape == y_cl.shape == e_cl.shape) or y_cl.size == 0:
            raise ValueError("xi_cl input arrays must be non-empty and have identical shapes.")
        if np.any(e_cl <= 0.0):
            raise ValueError("xi_cl_err must be strictly positive.")
        t_cl = evaluate_xi_cluster_lambda_2h(
            r_cl,
            p_cl,
            R_ap_hiMpc,
            z_eff,
            unit_cfg,
            M_200m_hiMsun=M_200m_hiMsun,
            host_bias=host_bias,
            R_excl_hiMpc=R_excl_cl_hiMpc,
            cosmo_bundle=bundle,
        )
        inv_var = 1.0 / (e_cl * e_cl)
        a2 = float(np.sum((t_cl * t_cl) * inv_var))
        b1 = float(np.sum((y_cl * t_cl) * inv_var))
        n_pts += int(y_cl.size)

    def _chi2(b_val: float) -> float:
        val = 0.0
        if has_ll:
            val += float(np.sum(((y_ll - (b_val * b_val) * t_ll) / e_ll) ** 2))
        if has_cl:
            val += float(np.sum(((y_cl - b_val * t_cl) / e_cl) ** 2))
        return val

    # Stationary condition: 0.5 * d(chi^2)/db = 2*a4*b^3 + (a2 - 2*b2)*b - b1 = 0
    if not has_ll:
        if a2 <= 0.0 or b1 <= 0.0:
            raise ValueError("xi_cl observations do not admit a positive richness bias b_bar_lambda.")
        b_best = b1 / a2
    elif not has_cl:
        if a4 <= 0.0 or b2 <= 0.0:
            raise ValueError("xi_ll observations do not admit a positive richness bias b_bar_lambda.")
        b_best = math.sqrt(b2 / a4)
    else:
        roots = np.roots(np.array([2.0 * a4, 0.0, a2 - 2.0 * b2, -b1], dtype=np.float64))
        real_pos = [
            float(rt.real)
            for rt in roots
            if abs(float(rt.imag)) < 1.0e-9 and float(rt.real) > 0.0
        ]
        if not real_pos:
            raise ValueError("Joint (xi_ll, xi_cl) data do not admit a positive richness bias b_bar_lambda.")
        b_best = min(real_pos, key=_chi2)

    chi2_min = _chi2(b_best)
    fisher = 4.0 * (b_best * b_best) * a4 + a2
    b_err = 1.0 / math.sqrt(max(fisher, 1.0e-30))
    bias_cfg = MeasuredRichnessBiasConfig(b_bar_lambda=b_best, b_bar_lambda_err=b_err)

    return RichnessBiasFitResult(
        b_bar_lambda=b_best,
        b_bar_lambda_err=b_err,
        chi2=chi2_min,
        ndof=max(n_pts - 1, 0),
        used_xi_lambda_lambda=has_ll,
        used_xi_cluster_lambda=has_cl,
        bias_config=bias_cfg,
        cosmology_note=model_cfg.cosmology_note,
    )


def truncated_nfw_projected_profile(
    R_phys_hiMpc: FloatArray | float,
    r_s_phys_hiMpc: float,
    r_trunc_phys_hiMpc: float,
) -> FloatArray:
    """Dimensionless 3D-truncated projected NFW profile ``f_trunc(R / r_s; r_trunc / r_s)``.

    Evaluates the exact analytic line-of-sight projection of a sharply
    3D-truncated NFW density profile ``rho(r) ~ (r/r_s)^-1 (1 + r/r_s)^-2``
    for ``r <= r_trunc`` (and zero for ``R >= r_trunc``):

    - ``x < 1``:
      ``[sqrt(tau^2 - x^2)/(tau + 1) - arccosh((x^2 + tau)/(x(tau + 1)))/sqrt(1 - x^2)] / (x^2 - 1)``
    - ``x > 1``:
      ``[sqrt(tau^2 - x^2)/(tau + 1) - arccos((x^2 + tau)/(x(tau + 1)))/sqrt(x^2 - 1)] / (x^2 - 1)``
    - ``x = 1``:
      ``sqrt(tau^2 - 1) * (tau + 2) / [3 (tau + 1)^2]``

    where ``x = R_phys / r_s_phys`` and ``tau = r_trunc_phys / r_s_phys``.
    Converges smoothly to the untruncated projected NFW profile as
    ``tau -> infinity`` with zero halo mass assumptions.

    Args:
        R_phys_hiMpc: Physical transverse separation ``R_phys`` in h^-1 Mpc.
        r_s_phys_hiMpc: Physical NFW scale radius ``r_s`` in h^-1 Mpc.
        r_trunc_phys_hiMpc: Physical 3D truncation radius ``r_trunc`` in h^-1 Mpc.

    Returns:
        Dimensionless projected profile values matching the shape of
        ``R_phys_hiMpc``.

    Raises:
        ValueError: If ``r_s_phys_hiMpc <= 0`` or ``r_trunc_phys_hiMpc <= 0``.
    """
    if r_s_phys_hiMpc <= 0.0:
        raise ValueError("r_s_phys_hiMpc must be strictly positive.")
    if r_trunc_phys_hiMpc <= 0.0:
        raise ValueError("r_trunc_phys_hiMpc must be strictly positive.")

    r_arr = np.asarray(R_phys_hiMpc, dtype=np.float64)
    x = np.maximum(r_arr / r_s_phys_hiMpc, 1.0e-8)
    tau = float(r_trunc_phys_hiMpc / r_s_phys_hiMpc)

    inside = (r_arr > 0.0) & (x < tau)
    x_in = np.where(inside, x, min(0.5 * tau, 0.5))
    s_term = np.sqrt(np.maximum(tau * tau - x_in * x_in, 0.0)) / (tau + 1.0)
    arg = (x_in * x_in + tau) / (x_in * (tau + 1.0))

    lt = x_in < 1.0 - 1.0e-5
    gt = x_in > 1.0 + 1.0e-5

    x_lt = np.where(lt, x_in, 0.5)
    arg_lt = np.where(lt, arg, 1.5)
    f_lt = (
        s_term - np.arccosh(np.maximum(arg_lt, 1.0)) / np.sqrt(np.maximum(1.0 - x_lt * x_lt, 1.0e-12))
    ) / np.minimum(x_lt * x_lt - 1.0, -1.0e-12)

    x_gt = np.where(gt, x_in, 2.0)
    arg_gt = np.where(gt, arg, 0.5)
    f_gt = (
        s_term - np.arccos(np.clip(arg_gt, -1.0, 1.0)) / np.sqrt(np.maximum(x_gt * x_gt - 1.0, 1.0e-12))
    ) / np.maximum(x_gt * x_gt - 1.0, 1.0e-12)

    f_eq = (
        math.sqrt(max(tau * tau - 1.0, 0.0)) * (tau + 2.0) / (3.0 * (tau + 1.0) ** 2)
        if tau > 1.0
        else 0.0
    )

    f_val = np.where(lt, f_lt, np.where(gt, f_gt, f_eq))
    return np.where(inside, np.maximum(f_val, 0.0), 0.0)


@timed
def fit_exppl_from_xi_lambda_lambda(
    R_hiMpc: FloatArray,
    xi_ll_obs: FloatArray,
    xi_ll_err: FloatArray,
    R_ap_hiMpc: float,
    z_eff: float,
    los_window: LineOfSightWindowConfig,
    *,
    r_0_hiMpc: float = 10.0,
    r_cut_hiMpc: float = 60.0,
) -> ExpPLCorrelationConfig:
    """Blindly fit cosmology-free ``ExpPL`` ``(amplitude, gamma)`` to displaced ``xi_{lambda lambda}``.

    Restricts the fit strictly to disjoint aperture pairs satisfying
    ``R > 2 * R_ap_hiMpc`` (zero shared galaxies) at ``pi = 0``, making zero
    ``CLensPy`` calls and using zero cosmology or mock information. Uses exact
    variable projection in ``amplitude`` to bracket the global minimum in
    ``gamma``, followed by bounded ``scipy.optimize.least_squares`` refinement.

    Args:
        R_hiMpc: Transverse comoving pair separations ``R`` in h^-1 Mpc.
        xi_ll_obs: Measured random-sightline auto-correlation ``xi_{lambda lambda}(R, 0)``.
        xi_ll_err: 1-sigma uncertainties on ``xi_ll_obs``.
        R_ap_hiMpc: Comoving aperture radius ``R_ap`` in h^-1 Mpc.
        z_eff: Effective redshift (stored for interface consistency; unused by ``ExpPL``).
        los_window: Unified line-of-sight window configuration.
        r_0_hiMpc: Fixed pivot radius ``r_0`` in h^-1 Mpc (default ``10.0``).
        r_cut_hiMpc: Fixed large-scale exponential cutoff ``r_cut`` in h^-1 Mpc
            (default ``60.0``).

    Returns:
        Fitted cosmology-free ``ExpPLCorrelationConfig``.

    Raises:
        ValueError: If array shapes mismatch, uncertainties are non-positive,
            fewer than 2 disjoint points satisfy ``R > 2 * R_ap_hiMpc``, or
            the observations do not admit a positive amplitude.
    """
    if R_ap_hiMpc <= 0.0:
        raise ValueError("R_ap_hiMpc must be strictly positive.")
    if r_0_hiMpc <= 0.0 or r_cut_hiMpc <= 0.0:
        raise ValueError("r_0_hiMpc and r_cut_hiMpc must be strictly positive.")

    r_arr = np.atleast_1d(np.asarray(R_hiMpc, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(xi_ll_obs, dtype=np.float64))
    e_arr = np.atleast_1d(np.asarray(xi_ll_err, dtype=np.float64))
    if not (r_arr.shape == y_arr.shape == e_arr.shape) or r_arr.ndim != 1:
        raise ValueError("R_hiMpc, xi_ll_obs, and xi_ll_err must be 1D arrays of identical shape.")
    if np.any(e_arr <= 0.0):
        raise ValueError("xi_ll_err must be strictly positive.")

    disjoint = r_arr > 2.0 * R_ap_hiMpc
    if int(np.sum(disjoint)) < 2:
        raise ValueError(
            "fit_exppl_from_xi_lambda_lambda requires at least 2 disjoint points "
            "with R_hiMpc > 2 * R_ap_hiMpc."
        )

    r_fit = r_arr[disjoint]
    y_fit = y_arr[disjoint]
    e_fit = e_arr[disjoint]
    pi_zero = np.zeros_like(r_fit)
    inv_var = 1.0 / (e_fit * e_fit)

    def _unit_template(gamma_val: float) -> FloatArray:
        cfg_unit = ExpPLCorrelationConfig(
            amplitude=1.0,
            gamma=float(gamma_val),
            r_0_hiMpc=r_0_hiMpc,
            r_cut_hiMpc=r_cut_hiMpc,
            los_window=los_window,
        )
        return evaluate_xi_lambda_lambda_lss(r_fit, pi_zero, R_ap_hiMpc, z_eff, cfg_unit)

    def _profile_chi2(gamma_val: float) -> float:
        tmpl = _unit_template(gamma_val)
        denom = float(np.sum((tmpl * tmpl) * inv_var))
        if denom <= 0.0:
            return 1.0e30
        amp_opt = float(np.sum((y_fit * tmpl) * inv_var)) / denom
        if amp_opt <= 0.0:
            return 1.0e30
        return float(np.sum(((y_fit - amp_opt * tmpl) / e_fit) ** 2))

    # Coarse 1D scan + bounded Brent refinement for guaranteed global optimum in gamma
    gamma_scan = np.linspace(0.60, 2.40, 10, dtype=np.float64)
    chi2_scan = np.array([_profile_chi2(float(g)) for g in gamma_scan], dtype=np.float64)
    idx_best = int(np.argmin(chi2_scan))
    g_lo = float(gamma_scan[max(idx_best - 1, 0)])
    g_hi = float(gamma_scan[min(idx_best + 1, len(gamma_scan) - 1)])
    opt_1d = minimize_scalar(_profile_chi2, bounds=(max(g_lo, 0.10), min(g_hi, 2.90)), method="bounded")
    gamma_init = float(opt_1d.x)

    tmpl_init = _unit_template(gamma_init)
    amp_init = float(np.sum((y_fit * tmpl_init) * inv_var)) / max(
        float(np.sum((tmpl_init * tmpl_init) * inv_var)), 1.0e-30
    )
    if amp_init <= 0.0:
        raise ValueError("Disjoint xi_{lambda lambda} observations do not admit a positive ExpPL amplitude.")

    def _residuals(theta: FloatArray) -> FloatArray:
        amp_v = math.exp(float(theta[0]))
        gam_v = float(theta[1])
        pred = amp_v * _unit_template(gam_v)
        return (pred - y_fit) / e_fit

    res = least_squares(
        _residuals,
        x0=np.array([math.log(amp_init), gamma_init], dtype=np.float64),
        bounds=(np.array([-14.0, 0.05], dtype=np.float64), np.array([8.0, 2.95], dtype=np.float64)),
        xtol=1.0e-10,
        ftol=1.0e-10,
    )
    amp_best = math.exp(float(res.x[0]))
    gamma_best = float(res.x[1])
    return ExpPLCorrelationConfig(
        amplitude=amp_best,
        gamma=gamma_best,
        r_0_hiMpc=r_0_hiMpc,
        r_cut_hiMpc=r_cut_hiMpc,
        los_window=los_window,
    )


@timed
def fit_satellite_scale_radius_from_inner_xi_cl(
    R_hiMpc: FloatArray,
    xi_cl_obs: FloatArray,
    xi_cl_err: FloatArray,
    R_lam_hiMpc: float,
    *,
    r_trunc_phys_hiMpc: float | None = None,
    z_eff: float = 0.4,
) -> tuple[float, float, float]:
    """Blindly fit physical satellite NFW scale radius ``r_s`` to inner ``xi_{c lambda}(R)``.

    Fits a 3D-truncated projected NFW profile
    ``xi_{c lambda}^{1h}(R) = amp_1h * f_trunc(R_phys / r_s; r_trunc / r_s)``
    to the inner 1-halo core (``0 < R_hiMpc <= R_lam_hiMpc`` and
    ``R_phys < r_trunc_phys_hiMpc``), converting comoving ``R_hiMpc`` to
    physical ``R_phys = R_hiMpc / (1 + z_eff)``. Requires zero halo masses and
    zero ``CLensPy`` calls.

    Args:
        R_hiMpc: Comoving transverse separations ``R`` in h^-1 Mpc.
        xi_cl_obs: Measured stacked cluster-richness correlation ``xi_{c lambda}(R)``.
        xi_cl_err: 1-sigma uncertainties on ``xi_cl_obs``.
        R_lam_hiMpc: Comoving cluster aperture radius ``R_lambda`` in h^-1 Mpc
            defining the outer boundary of the inner 1-halo core fit.
        r_trunc_phys_hiMpc: Optional physical 3D truncation radius in h^-1 Mpc.
            Defaults to ``2.0 * R_lam_hiMpc / (1 + z_eff)`` (matching the
            two-aperture physical boundary where 1-halo members vanish).
        z_eff: Effective redshift used to convert comoving ``R_hiMpc`` to
            physical coordinates (default ``0.4``).

    Returns:
        Tuple ``(r_s_phys_hiMpc, amp_1h, chi2_red)`` where ``r_s_phys_hiMpc`` is
        the fitted physical satellite NFW scale radius in h^-1 Mpc, ``amp_1h``
        is the dimensionless 1-halo amplitude, and ``chi2_red`` is the reduced
        chi-squared ``chi^2 / max(N_core - 2, 1)``.

    Raises:
        ValueError: If array shapes mismatch, uncertainties are non-positive,
            fewer than 3 points lie inside the 1-halo core, or the inner
            profile does not admit a positive amplitude.
    """
    if R_lam_hiMpc <= 0.0:
        raise ValueError("R_lam_hiMpc must be strictly positive.")
    if z_eff < 0.0:
        raise ValueError("z_eff must be non-negative.")

    r_arr = np.atleast_1d(np.asarray(R_hiMpc, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(xi_cl_obs, dtype=np.float64))
    e_arr = np.atleast_1d(np.asarray(xi_cl_err, dtype=np.float64))
    if not (r_arr.shape == y_arr.shape == e_arr.shape) or r_arr.ndim != 1:
        raise ValueError("R_hiMpc, xi_cl_obs, and xi_cl_err must be 1D arrays of identical shape.")
    if np.any(e_arr <= 0.0):
        raise ValueError("xi_cl_err must be strictly positive.")

    r_phys = r_arr / (1.0 + float(z_eff))
    r_trunc = (
        float(r_trunc_phys_hiMpc)
        if r_trunc_phys_hiMpc is not None
        else float(2.0 * R_lam_hiMpc / (1.0 + float(z_eff)))
    )
    if r_trunc <= 0.0:
        raise ValueError("r_trunc_phys_hiMpc must be strictly positive.")

    inner = (r_arr > 0.0) & (r_arr <= R_lam_hiMpc) & (r_phys < r_trunc)
    if int(np.sum(inner)) < 3:
        raise ValueError(
            "fit_satellite_scale_radius_from_inner_xi_cl requires at least 3 inner "
            "points satisfying 0 < R_hiMpc <= R_lam_hiMpc and R_phys < r_trunc_phys_hiMpc."
        )

    r_fit = r_phys[inner]
    y_fit = y_arr[inner]
    e_fit = e_arr[inner]
    inv_var = 1.0 / (e_fit * e_fit)

    def _profile_chi2(ln_rs: float) -> float:
        rs_val = math.exp(ln_rs)
        tmpl = truncated_nfw_projected_profile(r_fit, rs_val, r_trunc)
        denom = float(np.sum((tmpl * tmpl) * inv_var))
        if denom <= 0.0:
            return 1.0e30
        amp_opt = float(np.sum((y_fit * tmpl) * inv_var)) / denom
        if amp_opt <= 0.0:
            return 1.0e30
        return float(np.sum(((y_fit - amp_opt * tmpl) / e_fit) ** 2))

    # Coarse log-grid scan in physical r_s in [0.02, 2.0] h^-1 Mpc + bounded Brent + least_squares
    ln_rs_lo, ln_rs_hi = math.log(0.02), math.log(2.0)
    ln_rs_scan = np.linspace(ln_rs_lo, ln_rs_hi, 25, dtype=np.float64)
    chi2_scan = np.array([_profile_chi2(float(x)) for x in ln_rs_scan], dtype=np.float64)
    idx_best = int(np.argmin(chi2_scan))
    b_lo = float(ln_rs_scan[max(idx_best - 1, 0)])
    b_hi = float(ln_rs_scan[min(idx_best + 1, len(ln_rs_scan) - 1)])
    opt_1d = minimize_scalar(_profile_chi2, bounds=(b_lo, b_hi), method="bounded")
    rs_init = math.exp(float(opt_1d.x))

    tmpl_init = truncated_nfw_projected_profile(r_fit, rs_init, r_trunc)
    amp_init = float(np.sum((y_fit * tmpl_init) * inv_var)) / max(
        float(np.sum((tmpl_init * tmpl_init) * inv_var)), 1.0e-30
    )
    if amp_init <= 0.0:
        raise ValueError("Inner xi_{c lambda} observations do not admit a positive 1-halo amplitude.")

    def _residuals(theta: FloatArray) -> FloatArray:
        rs_v = math.exp(float(theta[0]))
        amp_v = math.exp(float(theta[1]))
        pred = amp_v * truncated_nfw_projected_profile(r_fit, rs_v, r_trunc)
        return (pred - y_fit) / e_fit

    res = least_squares(
        _residuals,
        x0=np.array([math.log(rs_init), math.log(amp_init)], dtype=np.float64),
        bounds=(
            np.array([math.log(0.01), -12.0], dtype=np.float64),
            np.array([math.log(5.0), 16.0], dtype=np.float64),
        ),
        xtol=1.0e-10,
        ftol=1.0e-10,
    )
    rs_best = math.exp(float(res.x[0]))
    amp_best = math.exp(float(res.x[1]))
    chi2_val = float(np.sum(res.fun * res.fun))
    ndof = max(int(r_fit.size) - 2, 1)
    return rs_best, amp_best, chi2_val / float(ndof)
