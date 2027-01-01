"""Exact fixed-threshold selection function S_kj, blind phi_tr deconvolution, and CLensPy HMF x HOD counts.

Implements Layer 3 Step-4 fixed-threshold optical cluster selection:

1. **Exact fixed-threshold cumulative and binned selection**
   ``S_lambda(lambda_cut | lambda_tr, z)``, ``S_k(lambda_tr, z)``, analytic
   color-stretch redshift-bin selection ``S_j(z | lambda_tr)``, and combined
   bin selection ``S_kj(lambda_tr, z) = S_k(lambda_tr, z) S_j(z | lambda_tr)``.
2. **Cosmology-free forward deconvolution** of the intrinsic richness abundance
   ``phi_tr(lambda_tr, z)`` (Modified Schechter or Penalized Log-Spline) under
   Poisson or jackknife Gaussian likelihoods with zero feedback loop into
   ``nu_grp``, yielding the Bayes posterior ``P(lambda_tr, z | k, j)``,
   sightline richness bias ``Delta lambda_{2h,kj}``, and excess companion halo
   count ``Delta N_{2h,kj} = Delta lambda_{2h,kj} / D_{lambda,kj}``.
3. **Cosmology-dependent CLensPy HMF x swappable intrinsic HOD** cluster counts
   ``N_ij`` accepting either ``CosmologyBundle`` or ``astropy.cosmology.FlatLambdaCDM``
   (explicitly flagged as fiducial or trial cosmology), with three swappable HOD
   models: Costanzi+21 central-plus-satellite Poisson, Gamma HOD, and Log-Normal HOD.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Annotated, Any, Literal

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from clenspy.cosmology import TinkerMassFunction
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from pydantic.dataclasses import dataclass
from scipy import optimize, special, stats
from scipy.interpolate import BSpline

from redmapper_selfunc.cosmology.background import (
    CosmologyBundle,
    cosmology_bundle_from_astropy,
)
from redmapper_selfunc.selection.sightline_distributions import SightlineDistributionResult
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
    redshift_bin_selection_probability,
)
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_STRICT_CFG = ConfigDict(extra="forbid", validate_assignment=True)
_STRICT_ARRAY_CFG = ConfigDict(
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)
_RESULT_CFG = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
_DEG2_TO_SR = (math.pi / 180.0) ** 2
_SQRT2 = math.sqrt(2.0)

HostExceedanceFn = Callable[[FloatArray, float, float, float], FloatArray]
SightlineDistProvider = (
    Callable[[float, float, float], SightlineDistributionResult] | SightlineDistributionResult
)


@functools.lru_cache(maxsize=16)
def _gh_std_normal(n_nodes: int) -> tuple[FloatArray, FloatArray]:
    """Cached standard-normal Gauss-Hermite nodes ``z_q`` and weights ``p_q``."""
    x_gh, w_gh = np.polynomial.hermite.hermgauss(n_nodes)
    return (
        np.asarray(_SQRT2 * x_gh, dtype=np.float64),
        np.asarray(w_gh / math.sqrt(math.pi), dtype=np.float64),
    )


def _trapezoid_weights(grid: FloatArray) -> FloatArray:
    """Return 1D composite trapezoidal integration weights for a strictly increasing grid."""
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size < 1:
        raise ValueError("Grid must be a non-empty 1D array")
    if g.size == 1:
        return np.ones(1, dtype=np.float64)
    if np.any(np.diff(g) <= 0.0):
        raise ValueError("Grid must be strictly increasing")
    w = np.zeros_like(g, dtype=np.float64)
    dx = np.diff(g)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    if g.size > 2:
        w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return w


def _cell_edges_from_grid(grid: FloatArray, *, floor: float = 0.0) -> FloatArray:
    """Construct monotonic cell edges bracketing each node in ``grid``."""
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size < 1:
        raise ValueError("Grid must be a non-empty 1D array")
    if g.size == 1:
        half = max(0.5 * float(g[0]), 0.5)
        return np.array([max(float(g[0]) - half, floor), float(g[0]) + half], dtype=np.float64)
    mids = 0.5 * (g[:-1] + g[1:])
    first = max(float(g[0]) - 0.5 * float(g[1] - g[0]), floor)
    last = float(g[-1]) + 0.5 * float(g[-1] - g[-2])
    return np.concatenate([np.array([first], dtype=np.float64), mids, np.array([last], dtype=np.float64)])


def _sightline_quadrature_nodes_and_weights(
    sd: SightlineDistributionResult,
) -> tuple[FloatArray, FloatArray]:
    """Extract exact probability-conserving quadrature nodes and weights from ``SightlineDistributionResult``."""
    grid = np.asarray(sd.grid_lambda, dtype=np.float64)
    cdf = np.asarray(sd.cdf, dtype=np.float64)
    if grid.size < 2:
        return grid.copy(), np.ones(grid.size, dtype=np.float64)

    residual_tail = max(1.0 - float(cdf[-1]), 0.0)
    if sd.kernel_type in ("cox_levy_lognormal", "compound_negative_binomial"):
        weights = np.empty_like(grid, dtype=np.float64)
        weights[0] = max(float(cdf[0]), 0.0)
        weights[1:] = np.maximum(np.diff(cdf), 0.0)
        if residual_tail > 0.0:
            weights[-1] += residual_tail
        total = float(np.sum(weights))
        if total > 0.0:
            weights /= total
        return grid, weights

    # Continuous sightline kernels: optional atom at 0 + exact cell masses on midpoints.
    dm = np.maximum(np.diff(cdf), 0.0)
    mids = 0.5 * (grid[:-1] + grid[1:])
    p0 = max(float(sd.zero_atom_mass), 0.0)

    parts_x: list[FloatArray] = []
    parts_w: list[FloatArray] = []
    if p0 > 0.0:
        parts_x.append(np.array([0.0], dtype=np.float64))
        parts_w.append(np.array([p0], dtype=np.float64))
    parts_x.append(mids)
    parts_w.append(dm)
    if residual_tail > 0.0:
        parts_x.append(np.array([float(grid[-1])], dtype=np.float64))
        parts_w.append(np.array([residual_tail], dtype=np.float64))

    nodes = np.concatenate(parts_x)
    weights = np.concatenate(parts_w)
    total = float(np.sum(weights))
    if total > 0.0:
        weights /= total
    return nodes, weights


def _resolve_sightline_dist(
    sightline_dist_fn: SightlineDistProvider,
    lambda_tr: float,
    z_eff: float,
    lambda_cut: float,
) -> SightlineDistributionResult:
    """Resolve either a callable sightline distribution provider or a pre-evaluated result."""
    if isinstance(sightline_dist_fn, SightlineDistributionResult):
        return sightline_dist_fn
    return sightline_dist_fn(lambda_tr, z_eff, lambda_cut)


def _compute_cumulative_selection_at_threshold(
    lambda_cut: float,
    lambda_tr_grid: FloatArray,
    z_eff: float,
    host_exceedance_fn: HostExceedanceFn,
    sightline_dist_fn: SightlineDistProvider,
) -> FloatArray:
    """Compute exact fixed-threshold cumulative selection ``S_lambda(lambda_cut | lambda_tr, z)``."""
    lam_grid = np.asarray(lambda_tr_grid, dtype=np.float64)
    n_l = lam_grid.size
    if math.isinf(lambda_cut) and lambda_cut > 0.0:
        return np.zeros(n_l, dtype=np.float64)

    s_cum = np.empty(n_l, dtype=np.float64)
    cached_static = isinstance(sightline_dist_fn, SightlineDistributionResult)
    static_nodes: FloatArray | None = None
    static_weights: FloatArray | None = None
    if cached_static:
        assert isinstance(sightline_dist_fn, SightlineDistributionResult)
        static_nodes, static_weights = _sightline_quadrature_nodes_and_weights(sightline_dist_fn)

    for idx, ltr in enumerate(lam_grid):
        ltr_f = float(ltr)
        if cached_static:
            assert static_nodes is not None and static_weights is not None
            x_nodes = static_nodes
            w_nodes = static_weights
        else:
            sd = _resolve_sightline_dist(sightline_dist_fn, ltr_f, float(z_eff), float(lambda_cut))
            x_nodes, w_nodes = _sightline_quadrature_nodes_and_weights(sd)

        deficit = float(lambda_cut) - x_nodes
        p_host = np.clip(
            np.asarray(host_exceedance_fn(deficit, ltr_f, float(z_eff), float(lambda_cut)), dtype=np.float64),
            0.0,
            1.0,
        )
        s_cum[idx] = float(np.clip(np.dot(w_nodes, p_host), 0.0, 1.0))

    return s_cum


def _compute_single_aperture_bin_sightline_moments(
    lambda_lo: float,
    lambda_hi: float,
    lambda_ref: float,
    lambda_tr_grid: FloatArray,
    z_eff: float,
    host_exceedance_fn: HostExceedanceFn,
    sightline_dist_fn: SightlineDistProvider,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute ``(Delta lambda_2h, D_lambda, mu_2h)`` for bin ``[lambda_lo, lambda_hi)`` at one aperture ``R_ref``.

    Evaluates both the sightline distribution ``P(lambda_2h | R_ref)`` and the
    conditional bin probability
    ``p_bin(x) = P(lambda_1h >= lambda_lo - x | R_ref) - P(lambda_1h >= lambda_hi - x | R_ref)``
    at the exact same reference aperture ``R_ref = R_lambda(lambda_ref)`` so that
    there is zero aperture-mismatch bias between lower and upper bin edges.
    """
    lam_grid = np.asarray(lambda_tr_grid, dtype=np.float64)
    n_l = lam_grid.size
    delta_lam_arr = np.zeros(n_l, dtype=np.float64)
    d_lam_arr = np.ones(n_l, dtype=np.float64)
    mu_2h_arr = np.zeros(n_l, dtype=np.float64)

    open_top = math.isinf(lambda_hi) and lambda_hi > 0.0
    cached_static = isinstance(sightline_dist_fn, SightlineDistributionResult)
    static_nodes: FloatArray | None = None
    static_weights: FloatArray | None = None
    static_mu: float = 0.0
    static_d: float = 1.0
    if cached_static:
        assert isinstance(sightline_dist_fn, SightlineDistributionResult)
        static_nodes, static_weights = _sightline_quadrature_nodes_and_weights(sightline_dist_fn)
        static_mu = float(sightline_dist_fn.mean)
        static_d = float(sightline_dist_fn.dispersion_D_lambda)

    for idx, ltr in enumerate(lam_grid):
        ltr_f = float(ltr)
        if cached_static:
            assert static_nodes is not None and static_weights is not None
            x_nodes = static_nodes
            w_nodes = static_weights
            mu_val = static_mu
            d_val = static_d
        else:
            sd = _resolve_sightline_dist(sightline_dist_fn, ltr_f, float(z_eff), float(lambda_ref))
            x_nodes, w_nodes = _sightline_quadrature_nodes_and_weights(sd)
            mu_val = float(sd.mean)
            d_val = float(sd.dispersion_D_lambda)

        p_lo = np.clip(
            np.asarray(
                host_exceedance_fn(float(lambda_lo) - x_nodes, ltr_f, float(z_eff), float(lambda_ref)),
                dtype=np.float64,
            ),
            0.0,
            1.0,
        )
        if open_top:
            p_bin = p_lo
        else:
            p_hi = np.clip(
                np.asarray(
                    host_exceedance_fn(float(lambda_hi) - x_nodes, ltr_f, float(z_eff), float(lambda_ref)),
                    dtype=np.float64,
                ),
                0.0,
                1.0,
            )
            p_bin = np.maximum(p_lo - p_hi, 0.0)

        s_ref = float(np.dot(w_nodes, p_bin))
        if s_ref > 1e-12:
            delta_lam_arr[idx] = float(np.dot(w_nodes * (x_nodes - mu_val), p_bin)) / s_ref
        else:
            delta_lam_arr[idx] = 0.0
        d_lam_arr[idx] = max(d_val, 1e-12)
        mu_2h_arr[idx] = mu_val

    return delta_lam_arr, d_lam_arr, mu_2h_arr


# ---------------------------------------------------------------------------
# Section 1: Cumulative and binned fixed-threshold selection S_lambda, S_kj
# ---------------------------------------------------------------------------


@timed
def compute_cumulative_richness_selection(
    lambda_cut: float,
    lambda_tr_grid: FloatArray,
    z_eff: float,
    host_exceedance_fn: HostExceedanceFn,
    sightline_dist_fn: SightlineDistProvider,
) -> FloatArray:
    """Compute exact fixed-threshold cumulative richness selection ``S_lambda(lambda_cut | lambda_tr, z)``.

    Evaluates

        S_lambda(lambda_cut | lambda_tr, z)
          = int_0^inf d lambda_2h P(lambda_2h) P(lambda_1h >= lambda_cut - lambda_2h)

    via exact probability-conserving quadrature on the 1D FFT sightline grid.

    Args:
        lambda_cut: Fixed selection threshold richness ``lambda_cut > 0`` (or ``+inf``).
        lambda_tr_grid: 1D array of intrinsic host richnesses ``lambda_tr > 0``.
        z_eff: Effective cluster redshift.
        host_exceedance_fn: Callable ``(deficit_grid, lambda_tr, z_eff, lambda_cut) -> FloatArray``
            returning conditional host-member exceedance probability
            ``P(lambda_1h >= deficit | lambda_tr, z_eff; lambda_cut)``.
        sightline_dist_fn: Pre-evaluated ``SightlineDistributionResult`` or callable
            ``(lambda_tr, z_eff, lambda_cut) -> SightlineDistributionResult``.

    Returns:
        Cumulative selection probability ``S_lambda`` in ``[0, 1]`` with shape
        matching ``lambda_tr_grid``.

    Raises:
        ValueError: If ``lambda_cut <= 0`` or ``lambda_tr_grid`` is invalid.
    """
    if lambda_cut <= 0.0:
        raise ValueError(f"lambda_cut must be positive, got {lambda_cut}")
    lam_grid = np.asarray(lambda_tr_grid, dtype=np.float64)
    if lam_grid.ndim != 1 or lam_grid.size < 1 or np.any(lam_grid <= 0.0):
        raise ValueError("lambda_tr_grid must be a 1D array of positive values")

    return _compute_cumulative_selection_at_threshold(
        lambda_cut,
        lam_grid,
        z_eff,
        host_exceedance_fn,
        sightline_dist_fn,
    )


@dataclass(config=_RESULT_CFG)
class BinnedSelectionMatrix:
    """Precomputed fixed-threshold bin selection matrix ``S_kj(lambda_tr, z)`` and sightline diagnostics.

    Attributes:
        lambda_edges: Richness bin edges ``[lambda_0, ..., lambda_K]`` (last edge may be ``inf``).
        z_bin_edges: Photometric redshift bin edges ``[z_0, ..., z_J]``.
        lambda_tr_grid: Intrinsic richness quadrature nodes, shape ``(n_lam_tr,)``.
        z_grid: True redshift quadrature nodes, shape ``(n_z,)``.
        d_lambda_tr: Integration weights on ``lambda_tr_grid``, shape ``(n_lam_tr,)``.
        dz_weights: Integration weights on ``z_grid``, shape ``(n_z,)``.
        S_cum: Cumulative richness selection at each edge, shape ``(n_lam_bins + 1, n_lam_tr, n_z)``.
        S_k: Richness-bin selection ``S_k(lambda_tr, z) = S_lambda(lambda_k) - S_lambda(lambda_{k+1})``,
            shape ``(n_lam_bins, n_lam_tr, n_z)``.
        S_j: Redshift-bin selection ``S_j(z | lambda_tr)``, shape ``(n_z_bins, n_lam_tr, n_z)``.
        S_kj: Combined bin selection ``S_kj(lambda_tr, z) = S_k(lambda_tr, z) * S_j(z | lambda_tr)``,
            shape ``(n_lam_bins, n_z_bins, n_lam_tr, n_z)``.
        delta_lambda_2h_bin: Single-aperture conditional sightline richness bias
            ``Delta lambda_2h(k | lambda_tr, z)`` evaluated at ``R_ref,k = R_lambda(lambda_ref,k)``,
            shape ``(n_lam_bins, n_lam_tr, n_z)``.
        D_lambda_bin: Sightline dispersion ``D_lambda = Var(lambda_2h) / mu_2h`` evaluated at
            each bin's single reference aperture ``R_ref,k``, shape ``(n_lam_bins, n_lam_tr, n_z)``.
        mu_2h_bin: Baseline mean sightline richness ``mu_2h`` evaluated at each bin's single
            reference aperture ``R_ref,k``, shape ``(n_lam_bins, n_lam_tr, n_z)``.
        lambda_ref_bins: Single reference richness ``lambda_ref,k`` defining the reference
            aperture ``R_ref,k`` for each bin (``sqrt(lambda_k * lambda_{k+1})`` for finite bins;
            ``lambda_k`` for an open upper bin), shape ``(n_lam_bins,)``.
    """

    lambda_edges: FloatArray
    z_bin_edges: FloatArray
    lambda_tr_grid: FloatArray
    z_grid: FloatArray
    d_lambda_tr: FloatArray
    dz_weights: FloatArray
    S_cum: FloatArray
    S_k: FloatArray
    S_j: FloatArray
    S_kj: FloatArray
    delta_lambda_2h_bin: FloatArray
    D_lambda_bin: FloatArray
    mu_2h_bin: FloatArray
    lambda_ref_bins: FloatArray

    @property
    def n_lam_bins(self) -> int:
        """Number of observed richness bins."""
        return int(self.S_k.shape[0])

    @property
    def n_z_bins(self) -> int:
        """Number of observed photometric-redshift bins."""
        return int(self.S_j.shape[0])

    def predict_counts_from_phi_tr(
        self,
        phi_tr_grid: FloatArray,
        area_deg2: float,
    ) -> FloatArray:
        """Predict binned cluster counts ``N_kj`` via a single vectorized matrix contraction.

        Args:
            phi_tr_grid: Intrinsic abundance ``phi_tr(lambda_tr, z) = d^3 N / (d lambda_tr dz dOmega)``
                in ``sr^-1`` per unit ``lambda_tr`` per unit ``z``, shape ``(n_lam_tr, n_z)``.
            area_deg2: Effective survey footprint area in square degrees.

        Returns:
            Predicted cluster counts ``N_kj`` of shape ``(n_lam_bins, n_z_bins)``.
        """
        phi = np.asarray(phi_tr_grid, dtype=np.float64)
        expected_shape = (self.lambda_tr_grid.size, self.z_grid.size)
        if phi.shape != expected_shape:
            raise ValueError(f"phi_tr_grid must have shape {expected_shape}, got {phi.shape}")
        omega_sr = float(area_deg2) * _DEG2_TO_SR
        weighted_phi = phi * self.d_lambda_tr[:, None] * self.dz_weights[None, :]
        return np.asarray(
            omega_sr * np.einsum("ijlz,lz->ij", self.S_kj, weighted_phi),
            dtype=np.float64,
        )


@timed
def compute_binned_selection_matrix(
    lambda_edges: FloatArray | list[float],
    z_bin_edges: FloatArray | list[float],
    lambda_tr_grid: FloatArray,
    z_grid: FloatArray,
    host_exceedance_fn: HostExceedanceFn,
    sightline_dist_fn: SightlineDistProvider,
    *,
    color_coord: ColorStretchCoordinate | None = None,
    photoz_cfg: PhotoZColorStretchConfig | None = None,
    d_lambda_tr: FloatArray | None = None,
    dz_weights: FloatArray | None = None,
) -> BinnedSelectionMatrix:
    """Precompute the exact fixed-threshold bin selection matrix ``S_kj(lambda_tr, z)``.

    Combines exact fixed-threshold richness-bin selection
    ``S_k(lambda_tr, z) = S_lambda(lambda_k) - S_lambda(lambda_{k+1})`` (each edge
    evaluated at its own fixed threshold aperture ``R_k = R_lambda(lambda_k)``) with
    the analytic color-stretch Student-t redshift-bin selection ``S_j(z | lambda_tr)``
    from ``survey/color_coordinate.py`` into ``S_kj = S_k * S_j``.

    For each richness bin ``k = [lambda_k, lambda_{k+1})``, the conditional sightline
    richness bias ``delta_lambda_2h_bin``, dispersion ``D_lambda_bin``, and baseline
    mean ``mu_2h_bin`` are evaluated consistently at a single bin reference aperture
    ``R_ref,k = R_lambda(lambda_ref,k)`` (with ``lambda_ref,k = sqrt(lambda_k * lambda_{k+1})``
    for finite bins and ``lambda_ref,k = lambda_k`` for an open top bin), eliminating
    mixed-aperture edge-difference artifacts when ``mu_2h(R)`` varies with aperture.

    Args:
        lambda_edges: Strictly increasing richness bin edges (length ``>= 2``; final
            edge may be ``np.inf``).
        z_bin_edges: Strictly increasing photometric-redshift bin edges (length ``>= 2``).
        lambda_tr_grid: Strictly increasing intrinsic richness quadrature grid.
        z_grid: Strictly increasing true-redshift quadrature grid (length ``>= 1``).
        host_exceedance_fn: Host-member exceedance callable
            ``(deficit_grid, lambda_tr, z_eff, lambda_cut) -> FloatArray``.
        sightline_dist_fn: Pre-evaluated ``SightlineDistributionResult`` or callable
            ``(lambda_tr, z_eff, lambda_cut) -> SightlineDistributionResult``.
        color_coord: Optional standalone Fisher ``ColorStretchCoordinate`` for
            analytic Student-t ``S_j(z | lambda_tr)``. When ``None``, uses indicator
            redshift-bin membership ``1(z_j^min <= z < z_j^max)``.
        photoz_cfg: Optional ``PhotoZColorStretchConfig`` paired with ``color_coord``.
        d_lambda_tr: Optional integration weights for ``lambda_tr_grid``. Defaults to
            composite trapezoidal weights.
        dz_weights: Optional integration weights for ``z_grid``. Defaults to
            trapezoidal weights when ``len(z_grid) >= 2``, or ``z_bin_edges[-1] - z_bin_edges[0]``
            when ``len(z_grid) == 1``.

    Returns:
        Precomputed ``BinnedSelectionMatrix`` ready for sub-millisecond forward
        count evaluations and deconvolution.

    Raises:
        ValueError: If edges or quadrature grids are non-monotonic or invalid.
    """
    l_edges = np.asarray(lambda_edges, dtype=np.float64)
    z_edges = np.asarray(z_bin_edges, dtype=np.float64)
    ltr_grid = np.asarray(lambda_tr_grid, dtype=np.float64)
    zg = np.asarray(z_grid, dtype=np.float64)

    if l_edges.ndim != 1 or l_edges.size < 2 or np.any(l_edges[:-1] <= 0.0) or np.any(np.diff(l_edges) <= 0.0):
        raise ValueError("lambda_edges must be a strictly increasing 1D array of positive values")
    if z_edges.ndim != 1 or z_edges.size < 2 or np.any(np.diff(z_edges) <= 0.0):
        raise ValueError("z_bin_edges must be a strictly increasing 1D array with >= 2 values")
    if ltr_grid.ndim != 1 or ltr_grid.size < 2 or np.any(ltr_grid <= 0.0) or np.any(np.diff(ltr_grid) <= 0.0):
        raise ValueError("lambda_tr_grid must be a strictly increasing 1D array of positive values")
    if zg.ndim != 1 or zg.size < 1 or (zg.size > 1 and np.any(np.diff(zg) <= 0.0)):
        raise ValueError("z_grid must be a strictly increasing 1D array")

    w_l = _trapezoid_weights(ltr_grid) if d_lambda_tr is None else np.asarray(d_lambda_tr, dtype=np.float64)
    if dz_weights is None:
        w_z = (
            np.array([float(z_edges[-1] - z_edges[0])], dtype=np.float64)
            if zg.size == 1
            else _trapezoid_weights(zg)
        )
    else:
        w_z = np.asarray(dz_weights, dtype=np.float64)

    if w_l.shape != ltr_grid.shape or w_z.shape != zg.shape:
        raise ValueError("Quadrature weights must match lambda_tr_grid and z_grid shapes")

    n_edges = l_edges.size
    n_k = n_edges - 1
    n_j = z_edges.size - 1
    n_l = ltr_grid.size
    n_z = zg.size

    s_cum = np.zeros((n_edges, n_l, n_z), dtype=np.float64)
    for ie, l_cut in enumerate(l_edges):
        for iz, z_val in enumerate(zg):
            s_cum[ie, :, iz] = _compute_cumulative_selection_at_threshold(
                float(l_cut),
                ltr_grid,
                float(z_val),
                host_exceedance_fn,
                sightline_dist_fn,
            )

    s_k = np.maximum(s_cum[:-1] - s_cum[1:], 0.0)

    # Single-aperture bin reference richness lambda_ref,k (geometric midpoint for finite bins,
    # lower threshold for an open upper bin) so Delta lambda_2h, D_lambda, and mu_2h are
    # evaluated consistently at one aperture R_ref,k with zero mixed-aperture edge-difference bias.
    lambda_ref_bins = np.empty(n_k, dtype=np.float64)
    delta_lam_2h_bin = np.zeros((n_k, n_l, n_z), dtype=np.float64)
    d_lam_bin = np.ones((n_k, n_l, n_z), dtype=np.float64)
    mu_2h_bin = np.zeros((n_k, n_l, n_z), dtype=np.float64)

    for ik in range(n_k):
        l_lo = float(l_edges[ik])
        l_hi = float(l_edges[ik + 1])
        l_ref = l_lo if (math.isinf(l_hi) and l_hi > 0.0) else math.sqrt(l_lo * l_hi)
        lambda_ref_bins[ik] = l_ref
        for iz, z_val in enumerate(zg):
            dl_v, d_v, mu_v = _compute_single_aperture_bin_sightline_moments(
                l_lo,
                l_hi,
                l_ref,
                ltr_grid,
                float(z_val),
                host_exceedance_fn,
                sightline_dist_fn,
            )
            delta_lam_2h_bin[ik, :, iz] = dl_v
            d_lam_bin[ik, :, iz] = d_v
            mu_2h_bin[ik, :, iz] = mu_v

    # Analytic color-stretch Student-t redshift-bin selection S_j(z | lambda_tr).
    s_j = np.zeros((n_j, n_l, n_z), dtype=np.float64)
    if color_coord is not None:
        pzc = PhotoZColorStretchConfig() if photoz_cfg is None else photoz_cfg
        for ij in range(n_j):
            s_j[ij] = redshift_bin_selection_probability(
                zg[None, :],
                ltr_grid[:, None],
                float(z_edges[ij]),
                float(z_edges[ij + 1]),
                color_coord,
                pzc,
            )
    else:
        for ij in range(n_j):
            z_lo = float(z_edges[ij])
            z_hi = float(z_edges[ij + 1])
            if ij == n_j - 1:
                mask_z = (zg >= z_lo) & (zg <= z_hi)
            else:
                mask_z = (zg >= z_lo) & (zg < z_hi)
            s_j[ij, :, :] = mask_z[None, :].astype(np.float64)

    s_kj = s_k[:, None, :, :] * s_j[None, :, :, :]

    return BinnedSelectionMatrix(
        lambda_edges=l_edges,
        z_bin_edges=z_edges,
        lambda_tr_grid=ltr_grid,
        z_grid=zg,
        d_lambda_tr=w_l,
        dz_weights=w_z,
        S_cum=s_cum,
        S_k=s_k,
        S_j=s_j,
        S_kj=s_kj,
        delta_lambda_2h_bin=delta_lam_2h_bin,
        D_lambda_bin=d_lam_bin,
        mu_2h_bin=mu_2h_bin,
        lambda_ref_bins=lambda_ref_bins,
    )


# ---------------------------------------------------------------------------
# Section 2: Cosmology-free mode — Direct forward deconvolution of phi_tr
# ---------------------------------------------------------------------------


class ModifiedSchechterAbundanceConfig(BaseModel):
    """Modified Schechter intrinsic richness abundance ``phi_tr(lambda_tr, z)``.

    Models::

        phi_tr(lambda_tr, z) = phi_star * (lambda_tr / lambda_star)^(-gamma)
                               * exp(-(lambda_tr / lambda_star)^beta)
                               * [(1 + z) / (1 + z_pivot)]^(z_evolution_slope)

    The default ``beta_init = 0.75`` with ``fix_beta = True`` matches the
    exponential tail scaling ``exp[-(lambda_tr / lambda_star)^(2*kappa/alpha_M)]``
    of Tinker08 HMF convolved with a smooth Poisson-LogNormal HOD to better than
    0.4% across ``lambda_tr in [15, 100]`` with three free parameters per slice;
    setting ``beta_init = 1.0`` and ``fix_beta = True`` recovers the standard
    three-parameter Schechter function.

    Attributes:
        form: Discriminator tag ``"modified_schechter"``.
        phi_star_init: Initial normalization ``phi_star`` in ``sr^-1`` per unit
            ``lambda_tr`` per unit ``z``.
        lambda_star_init: Initial exponential cutoff richness ``lambda_star``.
        gamma_init: Initial power-law slope ``gamma``.
        beta_init: Initial stretching exponent ``beta`` (default 0.75; 1.0 gives
            standard Schechter).
        fix_beta: If ``True``, hold ``beta = beta_init`` fixed during fitting.
        z_evolution_slope_init: Initial redshift evolution slope in ``(1 + z)``.
        fit_z_evolution: If ``True``, fit ``z_evolution_slope`` jointly across redshift bins.
        z_pivot: Pivot redshift for redshift evolution.
        lambda_star_bounds: Optimizer bounds on ``lambda_star``.
        gamma_bounds: Optimizer bounds on ``gamma``.
        beta_bounds: Optimizer bounds on ``beta``.
        z_evolution_bounds: Optimizer bounds on ``z_evolution_slope``.
    """

    model_config = _STRICT_CFG

    form: Literal["modified_schechter"] = "modified_schechter"
    phi_star_init: float = Field(default=5.0, gt=0.0)
    lambda_star_init: float = Field(default=35.0, gt=1.0)
    gamma_init: float = Field(default=1.5, gt=-2.0, lt=6.0)
    beta_init: float = Field(default=0.75, gt=0.1, le=5.0)
    fix_beta: bool = True
    z_evolution_slope_init: float = 0.0
    fit_z_evolution: bool = False
    z_pivot: float = Field(default=0.40, ge=0.0)
    lambda_star_bounds: tuple[float, float] = (5.0, 250.0)
    gamma_bounds: tuple[float, float] = (-1.5, 5.0)
    beta_bounds: tuple[float, float] = (0.3, 3.0)
    z_evolution_bounds: tuple[float, float] = (-8.0, 8.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ModifiedSchechterAbundanceConfig:
        if self.lambda_star_bounds[0] <= 0.0 or self.lambda_star_bounds[1] <= self.lambda_star_bounds[0]:
            raise ValueError("lambda_star_bounds must be positive and increasing")
        if self.gamma_bounds[1] <= self.gamma_bounds[0]:
            raise ValueError("gamma_bounds must be strictly increasing")
        if self.beta_bounds[0] <= 0.0 or self.beta_bounds[1] <= self.beta_bounds[0]:
            raise ValueError("beta_bounds must be positive and increasing")
        if self.z_evolution_bounds[1] <= self.z_evolution_bounds[0]:
            raise ValueError("z_evolution_bounds must be strictly increasing")
        return self


class PenalizedLogSplineAbundanceConfig(BaseModel):
    """Shape-free B-spline intrinsic richness abundance in ``ln lambda_tr`` with roughness penalty.

    Represents ``ln phi_tr(lambda_tr) = sum_m c_m B_m(ln lambda_tr)`` with
    second-difference roughness penalty
    ``P_reg = 0.5 * alpha_reg * sum_m (c_{m+2} - 2 c_{m+1} + c_m)^2``.

    Attributes:
        form: Discriminator tag ``"penalized_log_spline"``.
        n_knots: Number of B-spline basis functions ``M`` (must exceed ``spline_degree``).
        spline_degree: B-spline polynomial degree (default ``3``, cubic).
        alpha_reg: Second-difference roughness penalty strength ``alpha_reg >= 0``.
        z_evolution_slope_init: Initial redshift evolution slope in ``(1 + z)``.
        fit_z_evolution: If ``True``, fit ``z_evolution_slope`` jointly across redshift bins.
        z_pivot: Pivot redshift for redshift evolution.
        z_evolution_bounds: Optimizer bounds on ``z_evolution_slope``.
    """

    model_config = _STRICT_CFG

    form: Literal["penalized_log_spline"] = "penalized_log_spline"
    n_knots: int = Field(default=8, ge=4, le=32)
    spline_degree: int = Field(default=3, ge=1, le=3)
    alpha_reg: float = Field(default=1.0, ge=0.0)
    z_evolution_slope_init: float = 0.0
    fit_z_evolution: bool = False
    z_pivot: float = Field(default=0.40, ge=0.0)
    z_evolution_bounds: tuple[float, float] = (-8.0, 8.0)

    @model_validator(mode="after")
    def _validate_spline(self) -> PenalizedLogSplineAbundanceConfig:
        if self.n_knots <= self.spline_degree:
            raise ValueError(
                f"n_knots ({self.n_knots}) must be strictly greater than spline_degree ({self.spline_degree})"
            )
        if self.z_evolution_bounds[1] <= self.z_evolution_bounds[0]:
            raise ValueError("z_evolution_bounds must be strictly increasing")
        return self


TrueRichnessAbundanceConfig = Annotated[
    ModifiedSchechterAbundanceConfig | PenalizedLogSplineAbundanceConfig,
    Field(discriminator="form"),
]


@functools.lru_cache(maxsize=1)
def _abundance_type_adapter() -> TypeAdapter[TrueRichnessAbundanceConfig]:
    return TypeAdapter(TrueRichnessAbundanceConfig)


def parse_abundance_config(
    data: TrueRichnessAbundanceConfig | dict[str, Any] | str,
) -> TrueRichnessAbundanceConfig:
    """Deserialize and strictly validate a ``TrueRichnessAbundanceConfig``."""
    if isinstance(data, (ModifiedSchechterAbundanceConfig, PenalizedLogSplineAbundanceConfig)):
        return data
    adapter = _abundance_type_adapter()
    if isinstance(data, str):
        return adapter.validate_json(data)
    return adapter.validate_python(data)


def evaluate_modified_schechter_abundance(
    lambda_tr: FloatArray | float,
    z: FloatArray | float,
    *,
    phi_star: float,
    lambda_star: float,
    gamma: float,
    beta: float = 1.0,
    z_evolution_slope: float = 0.0,
    z_pivot: float = 0.40,
) -> FloatArray:
    """Evaluate the Modified Schechter abundance ``phi_tr(lambda_tr, z)``."""
    l_a = np.maximum(np.asarray(lambda_tr, dtype=np.float64), 1e-8)
    z_a = np.asarray(z, dtype=np.float64)
    ratio = l_a / float(lambda_star)
    ln_phi = (
        math.log(max(float(phi_star), 1e-300))
        - float(gamma) * np.log(ratio)
        - np.power(ratio, float(beta))
        + float(z_evolution_slope) * np.log((1.0 + z_a) / (1.0 + float(z_pivot)))
    )
    return np.asarray(np.exp(np.clip(ln_phi, -700.0, 700.0)), dtype=np.float64)


def _build_clamped_bspline_basis(
    ln_lambda_grid: FloatArray,
    n_basis: int,
    degree: int,
) -> FloatArray:
    """Evaluate a clamped B-spline design matrix ``B`` of shape ``(n_lam_tr, n_basis)``."""
    u = np.asarray(ln_lambda_grid, dtype=np.float64)
    u_min = float(u[0])
    u_max = float(u[-1])
    n_interior = n_basis - degree - 1
    if n_interior > 0:
        interior = np.linspace(u_min, u_max, n_interior + 2, dtype=np.float64)[1:-1]
    else:
        interior = np.empty(0, dtype=np.float64)
    knots = np.concatenate(
        [
            np.full(degree + 1, u_min, dtype=np.float64),
            interior,
            np.full(degree + 1, u_max, dtype=np.float64),
        ]
    )
    basis = BSpline.design_matrix(u, knots, degree).toarray()
    return np.asarray(basis, dtype=np.float64)


class ObservedClusterCountsData(BaseModel):
    """Strictly blind observed cluster number counts for forward deconvolution.

    Enforces ``extra="forbid"`` so simulation truth quantities (e.g., ``M200m``,
    ``halo_uid``, ``lam_tr``, ``phi_tr_true``) are rejected at validation time.

    Attributes:
        lambda_edges: Strictly increasing richness bin edges (length ``n_lam_bins + 1``).
        z_bin_edges: Strictly increasing redshift bin edges (length ``n_z_bins + 1``).
        counts_obs: Observed cluster counts, shape ``(n_lam_bins, n_z_bins)`` (or
            1D ``(n_lam_bins,)`` when ``n_z_bins == 1``, automatically reshaped).
        area_deg2: Effective survey footprint area in square degrees.
        cov_jackknife: Optional sky-jackknife covariance matrix of flattened
            counts ``(n_lam_bins * n_z_bins, n_lam_bins * n_z_bins)``.
    """

    model_config = _STRICT_ARRAY_CFG

    lambda_edges: FloatArray
    z_bin_edges: FloatArray
    counts_obs: FloatArray
    area_deg2: float = Field(gt=0.0, le=41253.0)
    cov_jackknife: FloatArray | None = None

    @model_validator(mode="after")
    def _validate_counts_data(self) -> ObservedClusterCountsData:
        le = np.asarray(self.lambda_edges, dtype=np.float64)
        ze = np.asarray(self.z_bin_edges, dtype=np.float64)
        if le.ndim != 1 or le.size < 2 or np.any(le[:-1] <= 0.0) or np.any(np.diff(le) <= 0.0):
            raise ValueError("lambda_edges must be strictly increasing positive values (last may be inf)")
        if ze.ndim != 1 or ze.size < 2 or np.any(np.diff(ze) <= 0.0):
            raise ValueError("z_bin_edges must be strictly increasing with >= 2 values")

        n_k = le.size - 1
        n_j = ze.size - 1
        c_obs = np.asarray(self.counts_obs, dtype=np.float64)
        if c_obs.ndim == 1 and n_j == 1 and c_obs.size == n_k:
            c_obs = c_obs[:, None]
        if c_obs.shape != (n_k, n_j):
            raise ValueError(f"counts_obs must have shape ({n_k}, {n_j}), got {c_obs.shape}")
        if np.any(c_obs < 0.0) or not np.all(np.isfinite(c_obs)):
            raise ValueError("counts_obs must be finite and non-negative")

        object.__setattr__(self, "lambda_edges", le)
        object.__setattr__(self, "z_bin_edges", ze)
        object.__setattr__(self, "counts_obs", c_obs)

        if self.cov_jackknife is not None:
            cov = np.asarray(self.cov_jackknife, dtype=np.float64)
            n_obs = n_k * n_j
            if cov.shape != (n_obs, n_obs):
                raise ValueError(f"cov_jackknife must have shape ({n_obs}, {n_obs}), got {cov.shape}")
            if not np.all(np.isfinite(cov)):
                raise ValueError("cov_jackknife must contain only finite entries")
            if not np.allclose(cov, cov.T, rtol=1e-6, atol=1e-10):
                raise ValueError("cov_jackknife must be symmetric")
            eigvals = np.linalg.eigvalsh(0.5 * (cov + cov.T))
            if float(np.min(eigvals)) <= 0.0:
                raise ValueError("cov_jackknife must be strictly positive definite")
            object.__setattr__(self, "cov_jackknife", 0.5 * (cov + cov.T))

        return self


@dataclass(config=_RESULT_CFG)
class DeconvolvedAbundanceResult:
    """Outputs of cosmology-free direct forward deconvolution of ``phi_tr(lambda_tr, z)``.

    Attributes:
        phi_tr_grid: Best-fit intrinsic abundance ``phi_tr(lambda_tr, z)``, shape ``(n_lam_tr, n_z)``.
        counts_model: Forward-modeled cluster counts ``N_kj^mod``, shape ``(n_lam_bins, n_z_bins)``.
        posterior_lambda_tr_z: Normalized Bayes posterior ``P(lambda_tr, z | k, j)``
            satisfying ``sum_{l,z} P * d_lambda_tr * dz_weights == 1`` for every occupied bin,
            shape ``(n_lam_bins, n_z_bins, n_lam_tr, n_z)``.
        delta_lambda_2h_kj: Posterior-averaged sightline richness bias ``Delta lambda_{2h,kj}``,
            shape ``(n_lam_bins, n_z_bins)``.
        D_lambda_kj: Posterior-averaged sightline dispersion ``D_{lambda,kj}``,
            shape ``(n_lam_bins, n_z_bins)``.
        delta_N_2h_kj: Excess companion halo count ``Delta N_{2h,kj} = Delta lambda_{2h,kj} / D_{lambda,kj}``,
            shape ``(n_lam_bins, n_z_bins)``.
        best_fit_params: Dictionary of fitted abundance parameters.
        neg_log_likelihood: Unpenalized data negative log-likelihood at the optimum.
        penalty: Roughness penalty ``P_reg`` at the optimum (0 for Modified Schechter).
        converged: Optimizer convergence flag.
        likelihood_mode: Likelihood used (``"poisson"`` or ``"jackknife"``).
        abundance_form: Abundance model form used.
    """

    phi_tr_grid: FloatArray
    counts_model: FloatArray
    posterior_lambda_tr_z: FloatArray
    delta_lambda_2h_kj: FloatArray
    D_lambda_kj: FloatArray
    delta_N_2h_kj: FloatArray
    best_fit_params: dict[str, Any]
    neg_log_likelihood: float
    penalty: float
    converged: bool
    likelihood_mode: Literal["poisson", "jackknife"]
    abundance_form: Literal["modified_schechter", "penalized_log_spline"]


@timed
def deconvolve_true_richness_abundance(
    counts_data: ObservedClusterCountsData,
    selection_matrix: BinnedSelectionMatrix,
    abundance_cfg: TrueRichnessAbundanceConfig | dict[str, Any],
    *,
    likelihood_mode: Literal["poisson", "jackknife"] = "poisson",
) -> DeconvolvedAbundanceResult:
    """Deconvolve intrinsic richness abundance ``phi_tr(lambda_tr, z)`` directly via forward matrix multiply.

    Holds ``selection_matrix`` (``S_kj``) fixed from blind Steps 1-3 with zero
    feedback loop into ``nu_grp``, fits ``phi_tr(lambda_tr, z)`` under either
    exact Poisson deviance or sky-jackknife Gaussian likelihood, and derives
    the Bayes posterior ``P(lambda_tr, z | k, j)``, mean sightline richness bias
    ``Delta lambda_{2h,kj}``, and excess companion halo count
    ``Delta N_{2h,kj} = Delta lambda_{2h,kj} / D_{lambda,kj}``.

    Args:
        counts_data: Strictly blind ``ObservedClusterCountsData``.
        selection_matrix: Precomputed ``BinnedSelectionMatrix`` matching the
            bin edges in ``counts_data``.
        abundance_cfg: Swappable ``TrueRichnessAbundanceConfig`` (``modified_schechter``
            or ``penalized_log_spline``).
        likelihood_mode: ``"poisson"`` (exact Poisson deviance) or ``"jackknife"``
            (Gaussian likelihood using ``counts_data.cov_jackknife``).

    Returns:
        ``DeconvolvedAbundanceResult`` containing best-fit ``phi_tr_grid``,
        forward counts, normalized Bayes posteriors, and sightline bias outputs.

    Raises:
        ValueError: If bin edges disagree or ``likelihood_mode == "jackknife"``
            without ``cov_jackknife``.
    """
    cfg = parse_abundance_config(abundance_cfg)
    if not np.allclose(counts_data.lambda_edges, selection_matrix.lambda_edges, equal_nan=False):
        raise ValueError("counts_data.lambda_edges must match selection_matrix.lambda_edges")
    if not np.allclose(counts_data.z_bin_edges, selection_matrix.z_bin_edges, equal_nan=False):
        raise ValueError("counts_data.z_bin_edges must match selection_matrix.z_bin_edges")

    if likelihood_mode == "jackknife":
        if counts_data.cov_jackknife is None:
            raise ValueError("likelihood_mode='jackknife' requires counts_data.cov_jackknife")
        cov_inv: FloatArray | None = np.asarray(
            np.linalg.inv(counts_data.cov_jackknife),
            dtype=np.float64,
        )
    elif likelihood_mode == "poisson":
        cov_inv = None
    else:
        raise ValueError(f"Unsupported likelihood_mode: {likelihood_mode!r}")

    n_k = selection_matrix.n_lam_bins
    n_j = selection_matrix.n_z_bins
    n_l = selection_matrix.lambda_tr_grid.size
    n_z = selection_matrix.z_grid.size
    n_obs = n_k * n_j

    omega_sr = float(counts_data.area_deg2) * _DEG2_TO_SR
    y_obs = counts_data.counts_obs.reshape(n_obs)
    ltr_grid = selection_matrix.lambda_tr_grid
    z_grid = selection_matrix.z_grid
    w_l = selection_matrix.d_lambda_tr
    w_z = selection_matrix.dz_weights

    # Precompute full forward tensor T_op[p, l, z] = Omega_eff * S_kj[k, j, l, z] * w_l * w_z.
    t_op_3d = (
        omega_sr
        * selection_matrix.S_kj.reshape(n_obs, n_l, n_z)
        * w_l[None, :, None]
        * w_z[None, None, :]
    )
    ln_z_ratio = np.log((1.0 + z_grid) / (1.0 + float(cfg.z_pivot)))

    def _data_nll_and_d_nmod(n_mod: FloatArray) -> tuple[float, FloatArray]:
        if likelihood_mode == "poisson":
            n_safe = np.maximum(n_mod, 1e-15)
            # Poisson negative log-likelihood offset by a constant data term (exact half-deviance >= 0).
            pos = y_obs > 0.0
            nll = float(
                np.sum(n_safe - y_obs)
                + np.sum(np.where(pos, y_obs * np.log(np.where(pos, y_obs / n_safe, 1.0)), 0.0))
            )
            grad_n = 1.0 - y_obs / n_safe
            return nll, np.asarray(grad_n, dtype=np.float64)

        assert cov_inv is not None
        resid = n_mod - y_obs
        cinv_r = cov_inv @ resid
        nll = 0.5 * float(np.dot(resid, cinv_r))
        return nll, np.asarray(cinv_r, dtype=np.float64)

    if isinstance(cfg, ModifiedSchechterAbundanceConfig):
        # Parameter vector: [ln_phi_star, ln_lambda_star, gamma, (optional beta), (optional z_slope)].
        def _unpack_schechter(theta: FloatArray) -> tuple[float, float, float, float, float]:
            ln_ps = float(theta[0])
            ln_ls = float(theta[1])
            gam = float(theta[2])
            idx = 3
            if cfg.fix_beta:
                bet = float(cfg.beta_init)
            else:
                bet = float(theta[idx])
                idx += 1
            if cfg.fit_z_evolution:
                z_sl = float(theta[idx])
            else:
                z_sl = float(cfg.z_evolution_slope_init)
            return ln_ps, ln_ls, gam, bet, z_sl

        def _obj_schechter(theta: FloatArray) -> tuple[float, FloatArray]:
            ln_ps, ln_ls, gam, bet, z_sl = _unpack_schechter(theta)
            l_star = math.exp(ln_ls)
            ratio = ltr_grid / l_star
            ln_r = np.log(ratio)
            r_pow = np.power(ratio, bet)

            ln_phi_l = ln_ps - gam * ln_r - r_pow
            phi_l = np.exp(np.clip(ln_phi_l, -700.0, 700.0))
            e_z = np.exp(np.clip(z_sl * ln_z_ratio, -50.0, 50.0))

            # Contract z first, then l -> sub-millisecond forward evaluation.
            t_eff = np.einsum("plz,z->pl", t_op_3d, e_z)
            n_mod = t_eff @ phi_l
            nll, g_n = _data_nll_and_d_nmod(n_mod)
            if not math.isfinite(nll):
                return 1e20, np.zeros_like(theta)

            # Gradient with respect to phi_l: g_phi_l = t_eff.T @ g_n.
            w_phi = (t_eff.T @ g_n) * phi_l
            g_ln_ps = float(np.sum(w_phi))
            g_ln_ls = float(np.sum(w_phi * (gam + bet * r_pow)))
            g_gam = float(np.sum(w_phi * (-ln_r)))

            grads: list[float] = [g_ln_ps, g_ln_ls, g_gam]
            if not cfg.fix_beta:
                grads.append(float(np.sum(w_phi * (-r_pow * ln_r))))
            if cfg.fit_z_evolution:
                t_phi = np.einsum("plz,l->pz", t_op_3d, phi_l)
                w_z_grad = (t_phi.T @ g_n) * e_z
                grads.append(float(np.sum(w_z_grad * ln_z_ratio)))
            return nll, np.asarray(grads, dtype=np.float64)

        # Smart amplitude rescaling before optimization.
        phi0_l = evaluate_modified_schechter_abundance(
            ltr_grid,
            cfg.z_pivot,
            phi_star=cfg.phi_star_init,
            lambda_star=cfg.lambda_star_init,
            gamma=cfg.gamma_init,
            beta=cfg.beta_init,
        )
        e0_z = np.exp(cfg.z_evolution_slope_init * ln_z_ratio)
        n0_sum = float(np.sum(np.einsum("plz,l,z->p", t_op_3d, phi0_l, e0_z)))
        y_sum = max(float(np.sum(y_obs)), 1.0)
        phi_star_scaled = cfg.phi_star_init * (y_sum / max(n0_sum, 1e-12))

        x0_list: list[float] = [
            math.log(max(phi_star_scaled, 1e-12)),
            math.log(cfg.lambda_star_init),
            cfg.gamma_init,
        ]
        bounds: list[tuple[float, float]] = [
            (-30.0, 30.0),
            (math.log(cfg.lambda_star_bounds[0]), math.log(cfg.lambda_star_bounds[1])),
            cfg.gamma_bounds,
        ]
        if not cfg.fix_beta:
            x0_list.append(cfg.beta_init)
            bounds.append(cfg.beta_bounds)
        if cfg.fit_z_evolution:
            x0_list.append(cfg.z_evolution_slope_init)
            bounds.append(cfg.z_evolution_bounds)

        x0 = np.asarray(x0_list, dtype=np.float64)
        res = optimize.minimize(
            _obj_schechter,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 600},
        )
        ln_ps, ln_ls, gam, bet, z_sl = _unpack_schechter(np.asarray(res.x, dtype=np.float64))
        phi_star_fit = math.exp(ln_ps)
        lambda_star_fit = math.exp(ln_ls)
        phi_tr_grid = evaluate_modified_schechter_abundance(
            ltr_grid[:, None],
            z_grid[None, :],
            phi_star=phi_star_fit,
            lambda_star=lambda_star_fit,
            gamma=gam,
            beta=bet,
            z_evolution_slope=z_sl,
            z_pivot=cfg.z_pivot,
        )
        best_params: dict[str, Any] = {
            "phi_star": phi_star_fit,
            "lambda_star": lambda_star_fit,
            "gamma": gam,
            "beta": bet,
            "z_evolution_slope": z_sl,
        }
        data_nll = float(res.fun)
        pen_val = 0.0
        converged = bool(res.success)

    else:
        # Penalized B-spline in ln(lambda_tr) with second-difference roughness penalty.
        ln_l = np.log(ltr_grid)
        b_mat = _build_clamped_bspline_basis(ln_l, cfg.n_knots, cfg.spline_degree)
        n_b = cfg.n_knots
        d2 = np.diff(np.eye(n_b, dtype=np.float64), n=2, axis=0)
        p_mat = float(cfg.alpha_reg) * (d2.T @ d2)

        def _obj_spline(theta: FloatArray) -> tuple[float, FloatArray]:
            coeffs = theta[:n_b]
            z_sl = float(theta[n_b]) if cfg.fit_z_evolution else float(cfg.z_evolution_slope_init)
            ln_phi_l = b_mat @ coeffs
            phi_l = np.exp(np.clip(ln_phi_l, -50.0, 50.0))
            e_z = np.exp(np.clip(z_sl * ln_z_ratio, -50.0, 50.0))

            t_eff = np.einsum("plz,z->pl", t_op_3d, e_z)
            n_mod = t_eff @ phi_l
            nll, g_n = _data_nll_and_d_nmod(n_mod)
            pen = 0.5 * float(coeffs @ (p_mat @ coeffs))
            total_obj = nll + pen
            if not math.isfinite(total_obj):
                return 1e20, np.zeros_like(theta)

            w_phi = (t_eff.T @ g_n) * phi_l
            g_c = b_mat.T @ w_phi + (p_mat @ coeffs)
            if cfg.fit_z_evolution:
                t_phi = np.einsum("plz,l->pz", t_op_3d, phi_l)
                w_z_grad = (t_phi.T @ g_n) * e_z
                g_z = float(np.sum(w_z_grad * ln_z_ratio))
                return total_obj, np.concatenate([g_c, np.array([g_z], dtype=np.float64)])
            return total_obj, np.asarray(g_c, dtype=np.float64)

        # Initialize smoothly on a power law matched to observed total count.
        u_mid = 0.5 * (float(ln_l[0]) + float(ln_l[-1]))
        u_knots = np.linspace(float(ln_l[0]), float(ln_l[-1]), n_b, dtype=np.float64)
        c0 = -2.0 * (u_knots - u_mid)
        phi0_l = np.exp(np.clip(b_mat @ c0, -50.0, 50.0))
        e0_z = np.exp(cfg.z_evolution_slope_init * ln_z_ratio)
        n0_sum = float(np.sum(np.einsum("plz,l,z->p", t_op_3d, phi0_l, e0_z)))
        y_sum = max(float(np.sum(y_obs)), 1.0)
        c0 = c0 + math.log(y_sum / max(n0_sum, 1e-12))

        if cfg.fit_z_evolution:
            x0_sp = np.concatenate([c0, np.array([cfg.z_evolution_slope_init], dtype=np.float64)])
            bounds_sp = [(-40.0, 40.0)] * n_b + [cfg.z_evolution_bounds]
        else:
            x0_sp = c0
            bounds_sp = [(-40.0, 40.0)] * n_b

        res_sp = optimize.minimize(
            _obj_spline,
            x0_sp,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_sp,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 800},
        )
        c_fit = np.asarray(res_sp.x[:n_b], dtype=np.float64)
        z_sl_fit = float(res_sp.x[n_b]) if cfg.fit_z_evolution else float(cfg.z_evolution_slope_init)
        phi_l_fit = np.exp(np.clip(b_mat @ c_fit, -50.0, 50.0))
        e_z_fit = np.exp(np.clip(z_sl_fit * ln_z_ratio, -50.0, 50.0))
        phi_tr_grid = phi_l_fit[:, None] * e_z_fit[None, :]
        pen_val = 0.5 * float(c_fit @ (p_mat @ c_fit))
        data_nll = float(res_sp.fun) - pen_val
        converged = bool(res_sp.success)
        best_params = {
            "spline_coeffs": c_fit.tolist(),
            "z_evolution_slope": z_sl_fit,
            "alpha_reg": cfg.alpha_reg,
        }

    # Forward counts, Bayes posterior P(lambda_tr, z | k, j), and sightline richness biases.
    counts_model = selection_matrix.predict_counts_from_phi_tr(phi_tr_grid, counts_data.area_deg2)
    unnorm_post = omega_sr * phi_tr_grid[None, None, :, :] * selection_matrix.S_kj
    posterior = np.where(
        counts_model[:, :, None, None] > 1e-30,
        unnorm_post / np.maximum(counts_model[:, :, None, None], 1e-30),
        0.0,
    )

    # Exact quadrature weights over (lambda_tr, z) for posterior expectations.
    post_w = posterior * w_l[None, None, :, None] * w_z[None, None, None, :]
    delta_lam_2h_kj = np.einsum("ijlz,ilz->ij", post_w, selection_matrix.delta_lambda_2h_bin)
    d_lam_kj = np.einsum("ijlz,ilz->ij", post_w, selection_matrix.D_lambda_bin)
    delta_n_2h_kj = np.where(d_lam_kj > 1e-12, delta_lam_2h_kj / np.maximum(d_lam_kj, 1e-12), 0.0)

    return DeconvolvedAbundanceResult(
        phi_tr_grid=np.asarray(phi_tr_grid, dtype=np.float64),
        counts_model=np.asarray(counts_model, dtype=np.float64),
        posterior_lambda_tr_z=np.asarray(posterior, dtype=np.float64),
        delta_lambda_2h_kj=np.asarray(delta_lam_2h_kj, dtype=np.float64),
        D_lambda_kj=np.asarray(d_lam_kj, dtype=np.float64),
        delta_N_2h_kj=np.asarray(delta_n_2h_kj, dtype=np.float64),
        best_fit_params=best_params,
        neg_log_likelihood=data_nll,
        penalty=pen_val,
        converged=converged,
        likelihood_mode=likelihood_mode,
        abundance_form=cfg.form,
    )


# ---------------------------------------------------------------------------
# Section 3: Cosmology-dependent mode — CLensPy HMF x swappable intrinsic HOD
# ---------------------------------------------------------------------------


class Costanzi21PoissonHODConfig(BaseModel):
    """Costanzi et al. (2021) central-plus-satellite Poisson-LogNormal intrinsic HOD.

    Models intrinsic richness ``lambda_tr = 1 + N_sat`` for halos with
    ``M > M_min``, where ``N_sat | mu_sat ~ Poisson(mu_sat)`` and
    ``ln mu_sat ~ N(ln mu_bar_sat - 0.5 * sigma_intr^2, sigma_intr^2)`` around

        mu_bar_sat(M, z) = [(M - M_min) / (M_1 - M_min)]^(alpha_sat)
                           * [(1 + z) / (1 + z_pivot)]^(gamma_z).

    Attributes:
        hod_type: Discriminator tag ``"costanzi21_poisson"``.
        M_min_hiMsun: Minimum halo mass ``M_min`` in h^-1 Msun hosting a central galaxy.
        M_1_hiMsun: Characteristic satellite mass scale ``M_1 > M_min`` in h^-1 Msun.
        alpha_sat: Satellite power-law mass slope ``alpha_sat``.
        sigma_intr: Intrinsic lognormal scatter in the satellite expectation
            (0 recovers pure Poisson satellites).
        z_pivot: Pivot redshift for redshift evolution.
        gamma_z: Redshift evolution exponent in ``(1 + z) / (1 + z_pivot)``.
        n_gh_nodes: Number of Gauss-Hermite nodes for marginalizing ``sigma_intr > 0``.
    """

    model_config = _STRICT_CFG

    hod_type: Literal["costanzi21_poisson"] = "costanzi21_poisson"
    M_min_hiMsun: float = Field(default=5.0e11, gt=0.0)
    M_1_hiMsun: float = Field(default=8.0e12, gt=0.0)
    alpha_sat: float = Field(default=0.95, gt=0.1, le=3.0)
    sigma_intr: float = Field(default=0.20, ge=0.0, le=1.5)
    z_pivot: float = Field(default=0.40, ge=0.0)
    gamma_z: float = Field(default=0.0, ge=-5.0, le=5.0)
    n_gh_nodes: int = Field(default=15, ge=5, le=64)

    @model_validator(mode="after")
    def _validate_masses(self) -> Costanzi21PoissonHODConfig:
        if self.M_1_hiMsun <= self.M_min_hiMsun:
            raise ValueError(
                f"M_1_hiMsun ({self.M_1_hiMsun:.3e}) must exceed M_min_hiMsun ({self.M_min_hiMsun:.3e})"
            )
        return self


class GammaHODConfig(BaseModel):
    """Gamma intrinsic richness occupation ``P_HOD(lambda_tr | M, z)``.

    Uses Gamma shape ``nu_h = sigma_intr^(-2)`` and mean richness
    ``mu_tr(M, z) = mu_piv * (M / M_pivot)^alpha_M * [(1 + z) / (1 + z_pivot)]^gamma_z``.

    Attributes:
        hod_type: Discriminator tag ``"gamma_hod"``.
        mu_piv: Mean intrinsic richness at ``(M_pivot_hiMsun, z_pivot)``.
        M_pivot_hiMsun: Pivot halo mass ``M_piv`` in h^-1 Msun.
        alpha_M: Mass power-law slope ``alpha_M``.
        sigma_intr: Fractional intrinsic dispersion setting ``nu_h = sigma_intr^(-2)``.
        z_pivot: Pivot redshift for redshift evolution.
        gamma_z: Redshift evolution exponent in ``(1 + z) / (1 + z_pivot)``.
    """

    model_config = _STRICT_CFG

    hod_type: Literal["gamma_hod"] = "gamma_hod"
    mu_piv: float = Field(default=20.0, gt=0.0)
    M_pivot_hiMsun: float = Field(default=1.15e14, gt=0.0)
    alpha_M: float = Field(default=0.95, gt=0.1, le=3.0)
    sigma_intr: float = Field(default=0.25, gt=0.0, le=2.0)
    z_pivot: float = Field(default=0.40, ge=0.0)
    gamma_z: float = Field(default=0.0, ge=-5.0, le=5.0)


class LogNormalHODConfig(BaseModel):
    """Log-Normal intrinsic richness occupation ``P_HOD(lambda_tr | M, z)``.

    Models ``ln lambda_tr ~ N(ln mu_tr - 0.5 * sigma_ln^2, sigma_ln^2)`` around
    ``mu_tr(M, z) = mu_sat_0 * (M / M_pivot)^alpha_sat * [(1 + z) / (1 + z_pivot)]^gamma_z``.

    Attributes:
        hod_type: Discriminator tag ``"lognormal_hod"``.
        mu_sat_0: Mean intrinsic richness at ``(M_pivot_hiMsun, z_pivot)``.
        M_pivot_hiMsun: Pivot halo mass ``M_piv`` in h^-1 Msun.
        alpha_sat: Mass power-law slope ``alpha_sat``.
        sigma_ln: Log-normal intrinsic richness scatter ``sigma_ln > 0``.
        z_pivot: Pivot redshift for redshift evolution.
        gamma_z: Redshift evolution exponent in ``(1 + z) / (1 + z_pivot)``.
    """

    model_config = _STRICT_CFG

    hod_type: Literal["lognormal_hod"] = "lognormal_hod"
    mu_sat_0: float = Field(default=20.0, gt=0.0)
    M_pivot_hiMsun: float = Field(default=1.15e14, gt=0.0)
    alpha_sat: float = Field(default=0.95, gt=0.1, le=3.0)
    sigma_ln: float = Field(default=0.25, gt=0.0, le=2.0)
    z_pivot: float = Field(default=0.40, ge=0.0)
    gamma_z: float = Field(default=0.0, ge=-5.0, le=5.0)


IntrinsicHODConfig = Annotated[
    Costanzi21PoissonHODConfig | GammaHODConfig | LogNormalHODConfig,
    Field(discriminator="hod_type"),
]


@functools.lru_cache(maxsize=1)
def _hod_type_adapter() -> TypeAdapter[IntrinsicHODConfig]:
    return TypeAdapter(IntrinsicHODConfig)


def parse_intrinsic_hod_config(
    data: IntrinsicHODConfig | dict[str, Any] | str,
) -> IntrinsicHODConfig:
    """Deserialize and strictly validate any ``IntrinsicHODConfig``."""
    if isinstance(data, (Costanzi21PoissonHODConfig, GammaHODConfig, LogNormalHODConfig)):
        return data
    adapter = _hod_type_adapter()
    if isinstance(data, str):
        return adapter.validate_json(data)
    return adapter.validate_python(data)


@timed
def evaluate_intrinsic_hod_weights(
    lambda_tr_grid: FloatArray,
    M_grid_hiMsun: FloatArray,
    z_grid: FloatArray,
    hod_cfg: IntrinsicHODConfig | dict[str, Any],
) -> FloatArray:
    """Evaluate exact cell-integrated HOD occupation weights ``P_HOD(lambda_tr | M, z)``.

    Computes exact CDF differences across cell edges bracketing ``lambda_tr_grid``
    so the discrete sum over ``lambda_tr`` preserves total probability mass on
    linear, integer, or log-spaced richness grids alike.

    Args:
        lambda_tr_grid: Strictly increasing intrinsic richness nodes, shape ``(n_lam_tr,)``.
        M_grid_hiMsun: Strictly increasing halo mass grid ``M_200m`` in h^-1 Msun,
            shape ``(n_M,)``.
        z_grid: Redshift grid, shape ``(n_z,)``.
        hod_cfg: Swappable ``IntrinsicHODConfig`` (or valid dict with ``hod_type``).

    Returns:
        Probability weight array ``W_hod`` of shape ``(n_M, n_lam_tr, n_z)`` with
        entries in ``[0, 1]`` and ``sum_l W_hod[m, l, z] <= 1``.
    """
    cfg = parse_intrinsic_hod_config(hod_cfg)
    ltr = np.asarray(lambda_tr_grid, dtype=np.float64)
    m_arr = np.asarray(M_grid_hiMsun, dtype=np.float64)
    z_arr = np.asarray(z_grid, dtype=np.float64)
    if ltr.ndim != 1 or ltr.size < 1 or np.any(ltr <= 0.0):
        raise ValueError("lambda_tr_grid must be a 1D array of positive values")
    if m_arr.ndim != 1 or m_arr.size < 1 or np.any(m_arr <= 0.0):
        raise ValueError("M_grid_hiMsun must be a 1D array of positive values")
    if z_arr.ndim != 1 or z_arr.size < 1:
        raise ValueError("z_grid must be a non-empty 1D array")

    edges = _cell_edges_from_grid(ltr, floor=0.0)
    n_m = m_arr.size
    n_l = ltr.size
    n_z = z_arr.size
    z_fac = np.power((1.0 + z_arr) / (1.0 + float(cfg.z_pivot)), float(cfg.gamma_z))

    if isinstance(cfg, Costanzi21PoissonHODConfig):
        # Integer satellite counts k = lambda_tr - 1 >= 0 captured between floor(edge - 1).
        k_edges = np.floor(edges - 1.0)
        above_min = m_arr > cfg.M_min_hiMsun
        mu_sat_m = np.where(
            above_min,
            np.power(
                np.maximum(m_arr - cfg.M_min_hiMsun, 0.0) / (cfg.M_1_hiMsun - cfg.M_min_hiMsun),
                cfg.alpha_sat,
            ),
            0.0,
        )
        mu_bar = mu_sat_m[:, None] * z_fac[None, :]  # (n_M, n_z)

        if cfg.sigma_intr > 0.0:
            z_gh, p_gh = _gh_std_normal(cfg.n_gh_nodes)
            g_gh = np.exp(cfg.sigma_intr * z_gh - 0.5 * cfg.sigma_intr * cfg.sigma_intr)
        else:
            p_gh = np.array([1.0], dtype=np.float64)
            g_gh = np.array([1.0], dtype=np.float64)

        w_hod = np.zeros((n_m, n_l, n_z), dtype=np.float64)
        for q in range(p_gh.size):
            mu_q = mu_bar * float(g_gh[q])  # (n_M, n_z)
            # CDF at each edge for all (M, z): shape (n_M, n_l + 1, n_z)
            cdf_q = np.where(
                above_min[:, None, None],
                stats.poisson.cdf(k_edges[None, :, None], np.maximum(mu_q[:, None, :], 0.0)),
                0.0,
            )
            w_hod += float(p_gh[q]) * np.maximum(np.diff(cdf_q, axis=1), 0.0)
        return np.asarray(w_hod, dtype=np.float64)

    if isinstance(cfg, GammaHODConfig):
        nu_h = 1.0 / (cfg.sigma_intr * cfg.sigma_intr)
        mu_tr = (
            cfg.mu_piv * np.power(m_arr / cfg.M_pivot_hiMsun, cfg.alpha_M)[:, None] * z_fac[None, :]
        )
        theta = np.maximum(mu_tr / nu_h, 1e-12)
        cdf = special.gammainc(nu_h, edges[None, :, None] / theta[:, None, :])
        return np.asarray(np.maximum(np.diff(cdf, axis=1), 0.0), dtype=np.float64)

    # LogNormalHODConfig
    mu_tr = (
        cfg.mu_sat_0 * np.power(m_arr / cfg.M_pivot_hiMsun, cfg.alpha_sat)[:, None] * z_fac[None, :]
    )
    mu_ln = np.log(np.maximum(mu_tr, 1e-12)) - 0.5 * cfg.sigma_ln * cfg.sigma_ln
    edges_pos = np.maximum(edges, 1e-12)
    z_edge = (np.log(edges_pos)[None, :, None] - mu_ln[:, None, :]) / cfg.sigma_ln
    cdf = np.where(edges[None, :, None] <= 0.0, 0.0, special.ndtr(z_edge))
    return np.asarray(np.maximum(np.diff(cdf, axis=1), 0.0), dtype=np.float64)


@dataclass(config=_RESULT_CFG)
class ClusterCountsPredictionResult:
    """Cosmology-dependent ``CLensPy`` HMF x intrinsic HOD cluster-count prediction.

    Attributes:
        counts_ij: Predicted cluster counts ``N_ij``, shape ``(n_lam_bins, n_z_bins)``.
        S_ij_mz: Mass-and-redshift bin selection ``S_ij(M, z)``, shape
            ``(n_lam_bins, n_z_bins, n_M, n_z)``.
        d3N_dlnM_dz_dOmega: Differential halo abundance ``d^3 N / (d ln M dz dOmega)``
            in ``sr^-1``, shape ``(n_M, n_z)``.
        M_grid_hiMsun: Halo mass grid ``M_200m`` in h^-1 Msun, shape ``(n_M,)``.
        z_grid: True redshift quadrature grid, shape ``(n_z,)``.
        omega_sr: Effective survey solid angle ``Omega_eff`` in steradians.
        hod_type: Intrinsic HOD family evaluated.
        cosmology_note: Explicit metadata string flagging fiducial or trial cosmology.
    """

    counts_ij: FloatArray
    S_ij_mz: FloatArray
    d3N_dlnM_dz_dOmega: FloatArray
    M_grid_hiMsun: FloatArray
    z_grid: FloatArray
    omega_sr: float
    hod_type: Literal["costanzi21_poisson", "gamma_hod", "lognormal_hod"]
    cosmology_note: str


@timed
def predict_cluster_counts_hmf_hod(
    selection_matrix_mz: BinnedSelectionMatrix | FloatArray,
    hod_cfg: IntrinsicHODConfig | dict[str, Any],
    cosmo_bundle: CosmologyBundle | FlatLambdaCDM,
    area_deg2: float,
    *,
    M_grid_hiMsun: FloatArray | None = None,
    lambda_tr_grid: FloatArray | None = None,
    z_grid: FloatArray | None = None,
    dz_weights: FloatArray | None = None,
    S_j: FloatArray | None = None,
    sigma_8: float | None = None,
    n_s: float | None = None,
    delta_hmf: float = 200.0,
) -> ClusterCountsPredictionResult:
    """Predict binned cluster counts ``N_ij`` from ``CLensPy`` HMF x swappable intrinsic HOD.

    Evaluates ``CLensPy``'s ``TinkerMassFunction`` in the provided fiducial or
    trial flat-LCDM cosmology (``CosmologyBundle`` or
    ``astropy.cosmology.FlatLambdaCDM``), marginalizes the selection matrix over
    the swappable intrinsic HOD to form

        S_ij(M, z) = sum_{lambda_tr} P_HOD(lambda_tr | M, z) S_i S_j,

    and integrates

        N_ij = Omega_eff * int dz d ln M (d^3 N / (d ln M dz dOmega)) S_ij(M, z)

    via vectorized ``np.einsum`` contraction.

    Args:
        selection_matrix_mz: Either a precomputed ``BinnedSelectionMatrix``
            (mass-independent ``S_kj`` of shape ``(n_lam_bins, n_z_bins, n_lam_tr, n_z)``),
            a mass-dependent 5D selection array ``S_ij(lambda_tr, M, z)`` of shape
            ``(n_lam_bins, n_z_bins, n_lam_tr, n_M, n_z)``, or a mass-dependent 4D
            richness selection array ``S_i(lambda_tr, M, z)`` of shape
            ``(n_lam_bins, n_lam_tr, n_M, n_z)`` paired with ``S_j``.
        hod_cfg: Swappable ``IntrinsicHODConfig`` (``costanzi21_poisson``,
            ``gamma_hod``, or ``lognormal_hod``).
        cosmo_bundle: ``CosmologyBundle`` or ``astropy.cosmology.FlatLambdaCDM``
            instance defining the fiducial or trial cosmology.
        area_deg2: Effective survey footprint area in square degrees (> 0).
        M_grid_hiMsun: Halo mass grid ``M_200m`` in h^-1 Msun. Defaults to
            80 log-spaced masses on ``[1e12, 3e15] h^-1 Msun`` when ``selection_matrix_mz``
            is a ``BinnedSelectionMatrix``.
        lambda_tr_grid: Required when ``selection_matrix_mz`` is a raw ndarray.
        z_grid: Required when ``selection_matrix_mz`` is a raw ndarray.
        dz_weights: Optional redshift quadrature weights (inferred from
            ``BinnedSelectionMatrix`` or trapezoidal rule on ``z_grid``).
        S_j: Redshift-bin selection ``(n_z_bins, n_lam_tr, n_z)`` required only
            when ``selection_matrix_mz`` is a 4D ``S_i`` ndarray.
        sigma_8: Optional ``sigma_8`` used when converting a ``FlatLambdaCDM``
            object into a ``CosmologyBundle``.
        n_s: Optional ``n_s`` used when converting a ``FlatLambdaCDM`` object.
        delta_hmf: Spherical overdensity threshold ``Delta_m`` for ``TinkerMassFunction``
            (default ``200.0``).

    Returns:
        ``ClusterCountsPredictionResult`` with ``counts_ij``, ``S_ij_mz``,
        ``d3N_dlnM_dz_dOmega``, and explicit fiducial/trial cosmology metadata.

    Raises:
        ValueError: If array shapes, areas, or mass grids are invalid.
    """
    if area_deg2 <= 0.0 or area_deg2 > 41253.0:
        raise ValueError(f"area_deg2 must lie in (0, 41253], got {area_deg2}")

    cfg = parse_intrinsic_hod_config(hod_cfg)
    if isinstance(cosmo_bundle, FlatLambdaCDM):
        bundle = cosmology_bundle_from_astropy(cosmo_bundle, sigma_8=sigma_8, n_s=n_s)
    elif isinstance(cosmo_bundle, CosmologyBundle):
        bundle = cosmo_bundle
    else:
        raise TypeError(
            f"cosmo_bundle must be CosmologyBundle or astropy.cosmology.FlatLambdaCDM, "
            f"got {type(cosmo_bundle).__name__}"
        )

    if isinstance(selection_matrix_mz, BinnedSelectionMatrix):
        ltr_arr = selection_matrix_mz.lambda_tr_grid
        z_arr = selection_matrix_mz.z_grid
        w_z = selection_matrix_mz.dz_weights if dz_weights is None else np.asarray(dz_weights, dtype=np.float64)
        m_arr = (
            np.geomspace(1.0e12, 3.0e15, 80, dtype=np.float64)
            if M_grid_hiMsun is None
            else np.asarray(M_grid_hiMsun, dtype=np.float64)
        )
        w_hod = evaluate_intrinsic_hod_weights(ltr_arr, m_arr, z_arr, cfg)
        s_ij_mz = np.einsum("mlz,ijlz->ijmz", w_hod, selection_matrix_mz.S_kj)
    else:
        sel_arr = np.asarray(selection_matrix_mz, dtype=np.float64)
        if lambda_tr_grid is None or z_grid is None or M_grid_hiMsun is None:
            raise ValueError(
                "Passing a raw selection array requires lambda_tr_grid, M_grid_hiMsun, and z_grid"
            )
        ltr_arr = np.asarray(lambda_tr_grid, dtype=np.float64)
        m_arr = np.asarray(M_grid_hiMsun, dtype=np.float64)
        z_arr = np.asarray(z_grid, dtype=np.float64)
        w_z = _trapezoid_weights(z_arr) if dz_weights is None else np.asarray(dz_weights, dtype=np.float64)
        w_hod = evaluate_intrinsic_hod_weights(ltr_arr, m_arr, z_arr, cfg)

        if sel_arr.ndim == 5:
            expected_5d = (ltr_arr.size, m_arr.size, z_arr.size)
            if sel_arr.shape[2:] != expected_5d:
                raise ValueError(f"5D selection array trailing shape must be {expected_5d}, got {sel_arr.shape[2:]}")
            s_ij_mz = np.einsum("mlz,ijlmz->ijmz", w_hod, sel_arr)
        elif sel_arr.ndim == 4:
            if S_j is None:
                raise ValueError("4D S_i(lambda_tr, M, z) array requires S_j(z | lambda_tr)")
            sj_arr = np.asarray(S_j, dtype=np.float64)
            if sel_arr.shape[1:] != (ltr_arr.size, m_arr.size, z_arr.size):
                raise ValueError("4D S_i shape mismatch with (lambda_tr_grid, M_grid_hiMsun, z_grid)")
            if sj_arr.shape[1:] != (ltr_arr.size, z_arr.size):
                raise ValueError("S_j shape mismatch with (lambda_tr_grid, z_grid)")
            s_ij_mz = np.einsum("mlz,ilmz,jlz->ijmz", w_hod, sel_arr, sj_arr)
        else:
            raise ValueError(
                f"selection_matrix_mz ndarray must have 4 or 5 dimensions, got {sel_arr.ndim}"
            )

    if m_arr.ndim != 1 or m_arr.size < 2 or np.any(m_arr <= 0.0) or np.any(np.diff(m_arr) <= 0.0):
        raise ValueError("M_grid_hiMsun must be strictly increasing positive masses (length >= 2)")
    if w_z.shape != z_arr.shape:
        raise ValueError("dz_weights shape must match z_grid")

    # CLensPy TinkerMassFunction in Mpc^-3 (masses in Msun) x comoving volume element in Mpc^3 sr^-1.
    hmf = TinkerMassFunction(
        cosmo=bundle.cosmo,
        k=bundle.pk_lin.k,
        pk=bundle.pk_lin.pk[0],
        delta=float(delta_hmf),
    )
    m_msun = m_arr / bundle.h
    dndlnm_raw = np.asarray(hmf.dndlnm(m_msun, z=z_arr), dtype=np.float64)
    if dndlnm_raw.ndim == 1:
        dndlnm_mz = dndlnm_raw[:, None]
    else:
        dndlnm_mz = dndlnm_raw.reshape(m_arr.size, z_arr.size)

    chi_mpc = np.atleast_1d(np.asarray(bundle.dist_model.chi(z_arr), dtype=np.float64))
    dchi_dz_mpc = np.atleast_1d(np.asarray(bundle.dist_model.dchi_dz(z_arr), dtype=np.float64))
    dV_dz_dOmega = (chi_mpc**2) * dchi_dz_mpc  # Mpc^3 sr^-1
    d3n = dndlnm_mz * dV_dz_dOmega[None, :]  # sr^-1 per d ln M per dz

    dlnm_w = _trapezoid_weights(np.log(m_arr))
    omega_sr = float(area_deg2) * _DEG2_TO_SR
    counts_ij = omega_sr * np.einsum("mz,ijmz,m,z->ij", d3n, s_ij_mz, dlnm_w, w_z)

    c = bundle.config
    cosmo_note = (
        f"Evaluated in fiducial/trial flat-LCDM cosmology via CLensPy TinkerMassFunction "
        f"(H0={c.H0:.2f}, Omega_m0={c.Omega_m0:.4f}, Omega_b0={c.Omega_b0:.4f}, "
        f"sigma_8={c.sigma_8:.4f}, n_s={c.n_s:.4f}, Delta={delta_hmf:.0f}m)."
    )

    return ClusterCountsPredictionResult(
        counts_ij=np.asarray(counts_ij, dtype=np.float64),
        S_ij_mz=np.asarray(s_ij_mz, dtype=np.float64),
        d3N_dlnM_dz_dOmega=np.asarray(d3n, dtype=np.float64),
        M_grid_hiMsun=m_arr,
        z_grid=z_arr,
        omega_sr=omega_sr,
        hod_type=cfg.hod_type,
        cosmology_note=cosmo_note,
    )


__all__ = [
    "BinnedSelectionMatrix",
    "ClusterCountsPredictionResult",
    "Costanzi21PoissonHODConfig",
    "DeconvolvedAbundanceResult",
    "GammaHODConfig",
    "IntrinsicHODConfig",
    "LogNormalHODConfig",
    "ModifiedSchechterAbundanceConfig",
    "ObservedClusterCountsData",
    "PenalizedLogSplineAbundanceConfig",
    "TrueRichnessAbundanceConfig",
    "compute_binned_selection_matrix",
    "compute_cumulative_richness_selection",
    "deconvolve_true_richness_abundance",
    "evaluate_intrinsic_hod_weights",
    "evaluate_modified_schechter_abundance",
    "parse_abundance_config",
    "parse_intrinsic_hod_config",
    "predict_cluster_counts_hmf_hod",
]
