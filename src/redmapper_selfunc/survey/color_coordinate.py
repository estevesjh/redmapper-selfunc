"""Standalone blind Fisher color-stretch coordinate s(z) and Student-t photo-z kernel.

Constructs the dimensionless red-sequence color-stretch coordinate

    s(z) = int_{z_0}^{z} dz' / sigma_c(z'),

strictly from redMaPPer survey calibration files (``parfile``, ``mstar``, and
survey band magnitude-error curves), and exposes the downstream color-stretch
Student-t photometric-redshift kernel used by 3D host recovery, analytic
redshift-bin selection S_j(z | lambda_tr), and neighbor color-overlap bounds.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import field
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass
from scipy import optimize, stats
from scipy.interpolate import CubicSpline, PchipInterpolator

from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_STRICT_CFG = ConfigDict(extra="forbid", validate_assignment=True)
_ARRAY_CFG = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


@dataclass(config=_STRICT_CFG)
class ColorStretchConfig:
    """Numerical configuration for constructing the Fisher color-stretch coordinate s(z).

    Attributes:
        z_min: Lower redshift edge of the tabulated coordinate grid.
        z_max: Upper redshift edge of the tabulated coordinate grid.
        z_ref: Reference redshift z_0 where s(z_0) = 0.
        n_grid: Number of uniform redshift knots between ``z_min`` and ``z_max``.
        mstar_offset: Magnitude offset relative to m*(z) for evaluating the color
            tangent vector and photometric errors (default ``+1.0`` gives m*(z) + 1).
        dz_diff: Central finite-difference half-step for d c_bar / dz at fixed magnitude.
        gl_order: Gauss-Legendre quadrature order per grid interval for integrating
            s(z) = int dz' / sigma_c(z').
    """

    z_min: float = Field(default=0.10, ge=0.0)
    z_max: float = Field(default=0.90, gt=0.0)
    z_ref: float = Field(default=0.10, ge=0.0)
    n_grid: int = Field(default=401, ge=16)
    mstar_offset: float = 1.0
    dz_diff: float = Field(default=1.0e-3, gt=0.0, lt=0.05)
    gl_order: int = Field(default=4, ge=2, le=16)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ColorStretchConfig:
        if self.z_max <= self.z_min:
            raise ValueError(f"z_max ({self.z_max}) must exceed z_min ({self.z_min})")
        if not (self.z_min <= self.z_ref <= self.z_max):
            raise ValueError(
                f"z_ref ({self.z_ref}) must lie within [z_min, z_max] = [{self.z_min}, {self.z_max}]"
            )
        return self


def make_band_error_interpolator(
    err_mag_grid: FloatArray,
    err_table: FloatArray,
) -> Callable[[FloatArray], FloatArray]:
    """Build a vectorized band magnitude-error callable from a tabulated error grid.

    Args:
        err_mag_grid: Strictly increasing apparent magnitude knots, shape ``(n_mag,)``.
        err_table: Magnitude errors sigma_b(m) per photometric band, shape
            ``(n_bands, n_mag)``.

    Returns:
        Callable mapping a 1D array of band magnitudes ``(n_bands,)`` to their
        corresponding 1-sigma photometric magnitude errors ``(n_bands,)``.

    Raises:
        ValueError: If array shapes are incompatible or magnitudes are non-monotonic.
    """
    m_grid = np.asarray(err_mag_grid, dtype=np.float64)
    e_tab = np.asarray(err_table, dtype=np.float64)
    if m_grid.ndim != 1 or m_grid.size < 2 or np.any(np.diff(m_grid) <= 0.0):
        raise ValueError("err_mag_grid must be a strictly increasing 1D array with >= 2 points")
    if e_tab.ndim != 2 or e_tab.shape[1] != m_grid.size:
        raise ValueError(
            f"err_table must have shape (n_bands, {m_grid.size}), got {e_tab.shape}"
        )
    if np.any(e_tab < 0.0) or not np.all(np.isfinite(e_tab)):
        raise ValueError("err_table must contain finite, non-negative magnitude errors")

    n_bands = e_tab.shape[0]
    m_lo = float(m_grid[0])
    m_hi = float(m_grid[-1])

    def _eval_band_errors(band_mags: FloatArray) -> FloatArray:
        mags = np.asarray(band_mags, dtype=np.float64)
        if mags.shape != (n_bands,):
            raise ValueError(f"Expected {n_bands} band magnitudes, got shape {mags.shape}")
        clipped = np.clip(mags, m_lo, m_hi)
        return np.array(
            [float(np.interp(clipped[b], m_grid, e_tab[b])) for b in range(n_bands)],
            dtype=np.float64,
        )

    return _eval_band_errors


def _fisher_sigma_c_at_z(
    z: float,
    c0_fn: Callable[[float], FloatArray],
    slope_fn: Callable[[float], FloatArray],
    cov_rs_fn: Callable[[float], FloatArray],
    mstar_fn: Callable[[float], float],
    band_err_fn: Callable[[FloatArray], FloatArray],
    m_piv_fn: Callable[[float], float],
    ref_band_idx: int,
    mstar_offset: float,
    dz_diff: float,
) -> float:
    """Evaluate local Fisher color-redshift uncertainty sigma_c(z) at a single redshift."""
    m_eval = float(mstar_fn(z)) + mstar_offset
    c0 = np.asarray(c0_fn(z), dtype=np.float64)
    s_rs = np.asarray(slope_fn(z), dtype=np.float64)
    m_piv = float(m_piv_fn(z))
    c_bar = c0 + s_rs * (m_eval - m_piv)

    # Tangent vector t(z) = partial c_bar(z; m) / partial z evaluated at fixed m = m_eval.
    zp = z + dz_diff
    zm = z - dz_diff
    c_p = np.asarray(c0_fn(zp), dtype=np.float64) + np.asarray(slope_fn(zp), dtype=np.float64) * (
        m_eval - float(m_piv_fn(zp))
    )
    c_m = np.asarray(c0_fn(zm), dtype=np.float64) + np.asarray(slope_fn(zm), dtype=np.float64) * (
        m_eval - float(m_piv_fn(zm))
    )
    t_vec = (c_p - c_m) / (2.0 * dz_diff)

    n_col = c_bar.size
    n_bands = n_col + 1
    ref_idx = ref_band_idx % n_bands

    # Reconstruct contiguous band magnitudes from the reference band (c_k = m_k - m_{k+1}).
    band_mags = np.empty(n_bands, dtype=np.float64)
    band_mags[ref_idx] = m_eval
    for k in range(ref_idx - 1, -1, -1):
        band_mags[k] = band_mags[k + 1] + c_bar[k]
    for k in range(ref_idx, n_col):
        band_mags[k + 1] = band_mags[k] - c_bar[k]

    sig_b = np.asarray(band_err_fn(band_mags), dtype=np.float64)
    if sig_b.shape != (n_bands,):
        raise ValueError(f"band_err_fn must return shape ({n_bands},), got {sig_b.shape}")
    var_b = sig_b * sig_b

    # Tridiagonal photometric color covariance C_phot.
    c_phot = np.zeros((n_col, n_col), dtype=np.float64)
    for k in range(n_col):
        c_phot[k, k] = var_b[k] + var_b[k + 1]
        if k + 1 < n_col:
            c_phot[k, k + 1] = -var_b[k + 1]
            c_phot[k + 1, k] = -var_b[k + 1]

    c_rs = np.asarray(cov_rs_fn(z), dtype=np.float64)
    if c_rs.shape != (n_col, n_col):
        raise ValueError(f"cov_rs_fn must return shape ({n_col}, {n_col}), got {c_rs.shape}")

    sig_m_ref_sq = float(var_b[ref_idx])
    c_col = c_rs + c_phot + sig_m_ref_sq * np.outer(s_rs, s_rs)
    fisher = float(t_vec @ np.linalg.solve(c_col, t_vec))
    if not np.isfinite(fisher) or fisher <= 0.0:
        raise ValueError(f"Non-positive Fisher information {fisher} at z={z:.5f}")
    return 1.0 / math.sqrt(fisher)


def _integrate_inv_sigma_gl(
    z_grid: FloatArray,
    inv_sigma_fn: Callable[[float], float],
    gl_order: int,
) -> FloatArray:
    """Integrate s(z) = int dz' / sigma_c(z') via Gauss-Legendre quadrature per interval."""
    gl_x, gl_w = np.polynomial.legendre.leggauss(gl_order)
    n_z = z_grid.size
    s_grid = np.zeros(n_z, dtype=np.float64)
    for i in range(n_z - 1):
        za = float(z_grid[i])
        zb = float(z_grid[i + 1])
        half = 0.5 * (zb - za)
        mid = 0.5 * (zb + za)
        ds_i = 0.0
        for q in range(gl_order):
            zq = mid + half * float(gl_x[q])
            ds_i += float(gl_w[q]) * inv_sigma_fn(zq)
        s_grid[i + 1] = s_grid[i] + half * ds_i
    return s_grid


@dataclass(config=_ARRAY_CFG)
class ColorStretchCoordinate:
    """Strictly monotonic Fisher color-stretch coordinate s(z) = int dz' / sigma_c(z').

    Attributes:
        z_grid: Strictly increasing redshift knots, shape ``(n_z,)``.
        s_grid: Strictly increasing color-stretch values with s(z_ref) = 0, shape ``(n_z,)``.
        sigma_c_grid: Positive local color-redshift uncertainty sigma_c(z), shape ``(n_z,)``.
        z_ref: Reference redshift z_0 where s(z_0) = 0.
    """

    z_grid: FloatArray
    s_grid: FloatArray
    sigma_c_grid: FloatArray
    z_ref: float = 0.10
    _s_interp: PchipInterpolator = field(init=False, repr=False)
    _z_interp: PchipInterpolator = field(init=False, repr=False)
    _sig_interp: PchipInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.z_grid = np.asarray(self.z_grid, dtype=np.float64)
        self.s_grid = np.asarray(self.s_grid, dtype=np.float64)
        self.sigma_c_grid = np.asarray(self.sigma_c_grid, dtype=np.float64)
        if self.z_grid.ndim != 1 or self.z_grid.size < 2:
            raise ValueError("z_grid must be a 1D array with at least 2 points")
        if self.s_grid.shape != self.z_grid.shape or self.sigma_c_grid.shape != self.z_grid.shape:
            raise ValueError("z_grid, s_grid, and sigma_c_grid must have identical 1D shapes")
        if np.any(np.diff(self.z_grid) <= 0.0):
            raise ValueError("z_grid must be strictly increasing")
        if np.any(np.diff(self.s_grid) <= 0.0):
            raise ValueError("s_grid must be strictly increasing")
        if np.any(self.sigma_c_grid <= 0.0) or not np.all(np.isfinite(self.sigma_c_grid)):
            raise ValueError("sigma_c_grid must be strictly positive and finite")

        self._s_interp = PchipInterpolator(self.z_grid, self.s_grid, extrapolate=False)
        self._z_interp = PchipInterpolator(self.s_grid, self.z_grid, extrapolate=False)
        self._sig_interp = PchipInterpolator(self.z_grid, self.sigma_c_grid, extrapolate=False)

    def s_of_z(self, z: FloatArray | float) -> FloatArray:
        """Evaluate the color-stretch coordinate s(z) with linear endpoint extrapolation.

        Args:
            z: Scalar or array of redshifts.

        Returns:
            Color-stretch coordinate s(z) matching the shape of ``z``.
        """
        z_a = np.asarray(z, dtype=np.float64)
        z_lo = float(self.z_grid[0])
        z_hi = float(self.z_grid[-1])
        z_clip = np.clip(z_a, z_lo, z_hi)
        s_val = np.asarray(self._s_interp(z_clip), dtype=np.float64)

        slope_lo = 1.0 / float(self.sigma_c_grid[0])
        slope_hi = 1.0 / float(self.sigma_c_grid[-1])
        s_val = np.where(z_a < z_lo, float(self.s_grid[0]) + slope_lo * (z_a - z_lo), s_val)
        s_val = np.where(z_a > z_hi, float(self.s_grid[-1]) + slope_hi * (z_a - z_hi), s_val)
        return np.asarray(s_val, dtype=np.float64)

    def sigma_c_of_z(self, z: FloatArray | float) -> FloatArray:
        """Evaluate the local Fisher color-redshift uncertainty sigma_c(z).

        Args:
            z: Scalar or array of redshifts.

        Returns:
            Positive uncertainty sigma_c(z) = (ds / dz)^{-1} matching the shape of ``z``.
        """
        z_a = np.asarray(z, dtype=np.float64)
        z_clip = np.clip(z_a, float(self.z_grid[0]), float(self.z_grid[-1]))
        return np.asarray(self._sig_interp(z_clip), dtype=np.float64)

    def z_of_s(self, s: FloatArray | float) -> FloatArray:
        """Invert the color-stretch coordinate to obtain redshift z(s).

        Applies a PCHIP initial guess followed by two Newton refinement steps so
        ``z_of_s(s_of_z(z)) == z`` holds to better than ``1e-10`` across the grid.

        Args:
            s: Scalar or array of color-stretch coordinates.

        Returns:
            Redshift z(s) matching the shape of ``s``.
        """
        s_a = np.asarray(s, dtype=np.float64)
        s_lo = float(self.s_grid[0])
        s_hi = float(self.s_grid[-1])
        s_clip = np.clip(s_a, s_lo, s_hi)
        z_val = np.asarray(self._z_interp(s_clip), dtype=np.float64)

        # Two Newton polish steps inside the tabulated range using exact ds/dz = 1 / sigma_c.
        inside = (s_a >= s_lo) & (s_a <= s_hi)
        if np.any(inside):
            z_in = np.asarray(z_val[inside] if z_val.ndim > 0 else z_val, dtype=np.float64)
            s_in = np.asarray(s_a[inside] if s_a.ndim > 0 else s_a, dtype=np.float64)
            for _ in range(3):
                res = self.s_of_z(z_in) - s_in
                deriv = np.asarray(self._s_interp.derivative()(np.clip(z_in, float(self.z_grid[0]), float(self.z_grid[-1]))), dtype=np.float64)
                z_in = np.clip(z_in - res / np.maximum(deriv, 1e-12), float(self.z_grid[0]), float(self.z_grid[-1]))
            if z_val.ndim == 0:
                z_val = np.asarray(z_in, dtype=np.float64)
            else:
                z_val = z_val.copy()
                z_val[inside] = z_in

        z_val = np.where(
            s_a < s_lo,
            float(self.z_grid[0]) + float(self.sigma_c_grid[0]) * (s_a - s_lo),
            z_val,
        )
        z_val = np.where(
            s_a > s_hi,
            float(self.z_grid[-1]) + float(self.sigma_c_grid[-1]) * (s_a - s_hi),
            z_val,
        )
        return np.asarray(z_val, dtype=np.float64)

    def delta_s(self, z_a: FloatArray | float, z_b: FloatArray | float) -> FloatArray:
        """Compute signed color-stretch separation Delta s = s(z_a) - s(z_b).

        Args:
            z_a: Target redshift(s).
            z_b: Reference redshift(s).

        Returns:
            Signed color-stretch separation ``s(z_a) - s(z_b)``.
        """
        return np.asarray(self.s_of_z(z_a) - self.s_of_z(z_b), dtype=np.float64)

    @classmethod
    @timed
    def from_arrays(
        cls,
        z_grid: FloatArray,
        sigma_c_grid: FloatArray,
        *,
        z_ref: float | None = None,
        gl_order: int = 4,
    ) -> ColorStretchCoordinate:
        """Build ``ColorStretchCoordinate`` from tabulated (z, sigma_c(z)) arrays.

        Args:
            z_grid: Strictly increasing redshift knots, shape ``(n_z,)``.
            sigma_c_grid: Positive local uncertainties sigma_c(z), shape ``(n_z,)``.
            z_ref: Reference redshift where s(z_ref) = 0 (defaults to ``z_grid[0]``).
            gl_order: Gauss-Legendre quadrature order per grid sub-interval.

        Returns:
            Constructed ``ColorStretchCoordinate`` instance.
        """
        z_a = np.asarray(z_grid, dtype=np.float64)
        sig_a = np.asarray(sigma_c_grid, dtype=np.float64)
        if np.any(sig_a <= 0.0) or not np.all(np.isfinite(sig_a)):
            raise ValueError("sigma_c_grid must be strictly positive and finite")
        sig_interp = PchipInterpolator(z_a, sig_a, extrapolate=False)
        s_raw = _integrate_inv_sigma_gl(z_a, lambda zv: 1.0 / float(sig_interp(zv)), gl_order)
        z0 = float(z_a[0]) if z_ref is None else float(z_ref)
        if not (float(z_a[0]) <= z0 <= float(z_a[-1])):
            raise ValueError(f"z_ref ({z0}) must lie within [{z_a[0]}, {z_a[-1]}]")
        s0 = float(PchipInterpolator(z_a, s_raw)(z0))
        return cls(z_grid=z_a, s_grid=s_raw - s0, sigma_c_grid=sig_a, z_ref=z0)

    @classmethod
    @timed
    def from_table(
        cls,
        z_grid: FloatArray,
        s_grid: FloatArray,
        *,
        z_ref: float | None = None,
    ) -> ColorStretchCoordinate:
        """Build ``ColorStretchCoordinate`` from a precomputed monotonic (z, s) table.

        Args:
            z_grid: Strictly increasing redshift knots, shape ``(n_z,)``.
            s_grid: Strictly increasing color-stretch values, shape ``(n_z,)``.
            z_ref: Optional reference redshift where s is shifted to zero.

        Returns:
            Constructed ``ColorStretchCoordinate`` instance.
        """
        z_a = np.asarray(z_grid, dtype=np.float64)
        s_a = np.asarray(s_grid, dtype=np.float64)
        spl = PchipInterpolator(z_a, s_a, extrapolate=False)
        ds_dz = np.maximum(np.asarray(spl.derivative()(z_a), dtype=np.float64), 1e-12)
        sig_c = 1.0 / ds_dz
        z0 = float(z_a[0]) if z_ref is None else float(z_ref)
        s_shift = s_a - float(spl(z0)) if z_ref is not None else s_a
        return cls(z_grid=z_a, s_grid=s_shift, sigma_c_grid=sig_c, z_ref=z0)

    @classmethod
    @timed
    def from_model_callables(
        cls,
        c0_fn: Callable[[float], FloatArray],
        slope_fn: Callable[[float], FloatArray],
        cov_rs_fn: Callable[[float], FloatArray],
        mstar_fn: Callable[[float], float],
        band_err_fn: Callable[[FloatArray], FloatArray],
        *,
        m_piv_fn: Callable[[float], float] | None = None,
        ref_band_idx: int = -1,
        config: ColorStretchConfig | None = None,
    ) -> ColorStretchCoordinate:
        """Construct the Fisher color-stretch coordinate s(z) from blind model callables.

        Implements the exact Fisher metric at m = m*(z) + mstar_offset:

            t(z) = partial c_bar(z; m) / partial z,
            C_col = C_RS(z) + C_phot(m, z) + sigma_{m_ref}^2 s_RS(z) s_RS(z)^T,
            sigma_c^{-2}(z) = t(z)^T C_col^{-1} t(z),
            s(z) = int_{z_0}^{z} dz' / sigma_c(z'),

        using Gauss-Legendre integration across every redshift sub-interval.

        Args:
            c0_fn: Callable returning pivot red-sequence colors c_0(z), shape ``(n_col,)``.
            slope_fn: Callable returning red-sequence color-magnitude slopes s_RS(z),
                shape ``(n_col,)``.
            cov_rs_fn: Callable returning intrinsic red-sequence covariance C_RS(z),
                shape ``(n_col, n_col)``.
            mstar_fn: Callable returning characteristic apparent magnitude m*(z).
            band_err_fn: Callable mapping band magnitudes ``(n_col + 1,)`` to 1-sigma
                photometric magnitude errors ``(n_col + 1,)``.
            m_piv_fn: Optional callable returning red-sequence pivot magnitude m_piv(z).
                Defaults to ``mstar_fn``.
            ref_band_idx: Index of the reference magnitude band (default ``-1``, reddest band).
            config: Optional ``ColorStretchConfig`` overriding grid bounds and quadrature order.

        Returns:
            Constructed ``ColorStretchCoordinate`` instance.
        """
        cfg = ColorStretchConfig() if config is None else config
        piv_fn = mstar_fn if m_piv_fn is None else m_piv_fn
        z_grid = np.linspace(cfg.z_min, cfg.z_max, cfg.n_grid, dtype=np.float64)

        def _sig_at(zv: float) -> float:
            return _fisher_sigma_c_at_z(
                zv,
                c0_fn=c0_fn,
                slope_fn=slope_fn,
                cov_rs_fn=cov_rs_fn,
                mstar_fn=mstar_fn,
                band_err_fn=band_err_fn,
                m_piv_fn=piv_fn,
                ref_band_idx=ref_band_idx,
                mstar_offset=cfg.mstar_offset,
                dz_diff=cfg.dz_diff,
            )

        sigma_c_grid = np.array([_sig_at(float(zv)) for zv in z_grid], dtype=np.float64)
        s_raw = _integrate_inv_sigma_gl(z_grid, lambda zv: 1.0 / _sig_at(zv), cfg.gl_order)
        s_ref = float(PchipInterpolator(z_grid, s_raw)(cfg.z_ref))
        return cls(
            z_grid=z_grid,
            s_grid=s_raw - s_ref,
            sigma_c_grid=sigma_c_grid,
            z_ref=cfg.z_ref,
        )

    @classmethod
    @timed
    def from_redmapper_parfile(
        cls,
        parfile_path: str | Path,
        mstar_path: str | Path,
        band_err_fn: Callable[[FloatArray], FloatArray],
        *,
        config: ColorStretchConfig | None = None,
        ref_band_idx: int = -1,
    ) -> ColorStretchCoordinate:
        """Build ``ColorStretchCoordinate`` directly from redMaPPer ``parfile`` and ``mstar`` FITS.

        Reads pivot colors ``C0{k}``, color-magnitude slopes ``SLOPE0{k}``, pivot
        magnitude ``PIVOTMAG``, intrinsic covariance matrix ``SIGMA``, and
        characteristic magnitude ``MSTAR`` strictly from blind survey calibration files.

        Args:
            parfile_path: Path to the redMaPPer red-sequence ``pars.fit`` FITS file.
            mstar_path: Path to the redMaPPer ``mstar`` FITS file with columns ``Z`` and ``MSTAR``.
            band_err_fn: Callable mapping band magnitudes ``(n_col + 1,)`` to 1-sigma
                photometric magnitude errors ``(n_col + 1,)``.
            config: Optional ``ColorStretchConfig`` overriding grid bounds and quadrature order.
            ref_band_idx: Reference magnitude band index (default ``-1``, reddest band).

        Returns:
            Constructed ``ColorStretchCoordinate`` instance.

        Raises:
            ValueError: If expected redMaPPer FITS columns are absent.
        """
        with fits.open(Path(mstar_path)) as h_ms:
            z_ms = np.asarray(h_ms[1].data["Z"], dtype=np.float64)
            m_ms = np.asarray(h_ms[1].data["MSTAR"], dtype=np.float64)
        mstar_spl = CubicSpline(z_ms, m_ms, extrapolate=True)

        with fits.open(Path(parfile_path)) as h_par:
            col_names = set(h_par[1].columns.names)
            row = h_par[1].data[0]
            n_col = 0
            while f"Z{n_col:02d}" in col_names and f"C{n_col:02d}" in col_names:
                n_col += 1
            if n_col == 0:
                raise ValueError(f"No Z00/C00 color spline columns found in {parfile_path}")

            c_spls = [
                CubicSpline(
                    np.asarray(row[f"Z{j:02d}"], dtype=np.float64),
                    np.asarray(row[f"C{j:02d}"], dtype=np.float64),
                    extrapolate=True,
                )
                for j in range(n_col)
            ]

            slope_spls: list[CubicSpline | None] = []
            for j in range(n_col):
                if f"ZS{j:02d}" in col_names and f"SLOPE{j:02d}" in col_names:
                    slope_spls.append(
                        CubicSpline(
                            np.asarray(row[f"ZS{j:02d}"], dtype=np.float64),
                            np.asarray(row[f"SLOPE{j:02d}"], dtype=np.float64),
                            extrapolate=True,
                        )
                    )
                else:
                    slope_spls.append(None)

            if "PIVOTMAG_Z" in col_names and "PIVOTMAG" in col_names:
                piv_spl: CubicSpline | None = CubicSpline(
                    np.asarray(row["PIVOTMAG_Z"], dtype=np.float64),
                    np.asarray(row["PIVOTMAG"], dtype=np.float64),
                    extrapolate=True,
                )
            else:
                piv_spl = None

            cov_z = np.asarray(row["COVMAT_Z"], dtype=np.float64)
            sig_raw = np.asarray(row["SIGMA"], dtype=np.float64).reshape(n_col, n_col, cov_z.size)
            sig_spls = [
                [CubicSpline(cov_z, sig_raw[a, b, :], extrapolate=True) for b in range(n_col)]
                for a in range(n_col)
            ]

        z_cov_lo, z_cov_hi = float(cov_z[0]), float(cov_z[-1])

        def _c0_fn(zv: float) -> FloatArray:
            return np.array([float(s(zv)) for s in c_spls], dtype=np.float64)

        def _slope_fn(zv: float) -> FloatArray:
            return np.array(
                [0.0 if s is None else float(s(zv)) for s in slope_spls],
                dtype=np.float64,
            )

        def _cov_rs_fn(zv: float) -> FloatArray:
            zc = float(np.clip(zv, z_cov_lo, z_cov_hi))
            sd = np.array([max(float(sig_spls[a][a](zc)), 1e-3) for a in range(n_col)], dtype=np.float64)
            cov = np.zeros((n_col, n_col), dtype=np.float64)
            for a in range(n_col):
                cov[a, a] = sd[a] * sd[a]
                for b in range(a + 1, n_col):
                    r_ab = float(np.clip(sig_spls[a][b](zc), -0.99, 0.99))
                    cov[a, b] = cov[b, a] = r_ab * sd[a] * sd[b]
            return cov

        def _mstar_fn(zv: float) -> float:
            return float(mstar_spl(zv))

        m_piv_fn = _mstar_fn if piv_spl is None else (lambda zv: float(piv_spl(zv)))
        return cls.from_model_callables(
            c0_fn=_c0_fn,
            slope_fn=_slope_fn,
            cov_rs_fn=_cov_rs_fn,
            mstar_fn=_mstar_fn,
            band_err_fn=band_err_fn,
            m_piv_fn=m_piv_fn,
            ref_band_idx=ref_band_idx,
            config=config,
        )


@dataclass(config=_STRICT_CFG)
class PhotoZColorStretchConfig:
    """Pydantic configuration for the color-stretch Student-t photo-z kernel.

    Models ``u_s = (Delta s_lambda - mu_s) / sigma_s(lambda_tr) ~ Student-t(nu_t)``
    with richness-dependent scale ``sigma_s(lambda_tr) = sigma_s_20 * (lambda_tr / lambda_pivot)^gamma_s``.

    Attributes:
        mu_s: Systematic mean offset mu_s in color-stretch units.
        sigma_s_20: Student-t scale sigma_{s,20} at pivot richness ``lambda_pivot``.
        gamma_s: Richness power-law exponent gamma_s for sigma_s(lambda_tr).
        nu_t: Student-t degrees of freedom nu_t (> 1).
        lambda_pivot: Richness pivot for the power-law scale relation (default 20).
        n_quad: Number of Gauss-Legendre quadrature nodes for ``photoz_quadrature_nodes``.
        u_max: Symmetric truncation half-width in standardized Student-t units u_s.
    """

    mu_s: float = 0.0
    sigma_s_20: float = Field(default=0.22, gt=0.0)
    gamma_s: float = -0.35
    nu_t: float = Field(default=4.5, gt=1.0)
    lambda_pivot: float = Field(default=20.0, gt=0.0)
    n_quad: int = Field(default=15, ge=3, le=65)
    u_max: float = Field(default=6.0, gt=1.0)


@dataclass(config=_ARRAY_CFG)
class PhotoZColorStretchKernel:
    """Color-stretch Student-t photometric-redshift distribution and selection operator.

    Attributes:
        color_coord: Standalone Fisher color-stretch coordinate s(z).
        config: Validated Student-t kernel parameters.
    """

    color_coord: ColorStretchCoordinate
    config: PhotoZColorStretchConfig = field(default_factory=PhotoZColorStretchConfig)

    def sigma_s(self, lambda_tr: FloatArray | float) -> FloatArray:
        """Evaluate richness-dependent color-stretch scale sigma_s(lambda_tr).

        Args:
            lambda_tr: Intrinsic richness value(s).

        Returns:
            Positive scale sigma_s(lambda_tr) in color-stretch units.
        """
        lam_a = np.maximum(np.asarray(lambda_tr, dtype=np.float64), 1.0)
        return np.asarray(
            self.config.sigma_s_20 * np.power(lam_a / self.config.lambda_pivot, self.config.gamma_s),
            dtype=np.float64,
        )

    def pdf_delta_s(
        self,
        delta_s: FloatArray | float,
        lambda_tr: FloatArray | float,
    ) -> FloatArray:
        """Evaluate Student-t probability density p(Delta s_lambda | lambda_tr).

        Args:
            delta_s: Color-stretch offset(s) Delta s_lambda = s(z_lam) - s(z).
            lambda_tr: Intrinsic richness value(s).

        Returns:
            Normalized density per unit color-stretch coordinate.
        """
        sig = self.sigma_s(lambda_tr)
        u_s = (np.asarray(delta_s, dtype=np.float64) - self.config.mu_s) / sig
        return np.asarray(stats.t.pdf(u_s, df=self.config.nu_t) / sig, dtype=np.float64)

    def pdf_z_lambda(
        self,
        z_lam: FloatArray | float,
        z_true: FloatArray | float,
        lambda_tr: FloatArray | float,
    ) -> FloatArray:
        """Evaluate photometric-redshift density p(z_lambda | z, lambda_tr) with ds/dz Jacobian.

        Args:
            z_lam: Observed cluster photometric redshift(s).
            z_true: True cluster redshift(s).
            lambda_tr: Intrinsic richness value(s).

        Returns:
            Normalized density per unit redshift z_lambda.
        """
        ds = self.color_coord.delta_s(z_lam, z_true)
        jac = 1.0 / self.color_coord.sigma_c_of_z(z_lam)
        return np.asarray(self.pdf_delta_s(ds, lambda_tr) * jac, dtype=np.float64)

    def quadrature_nodes(
        self,
        lambda_tr: float,
        z: float,
    ) -> tuple[FloatArray, FloatArray]:
        """Return Gauss-Legendre photo-z quadrature nodes (Delta z_q, w_q) for A_lambda^3D."""
        return photoz_quadrature_nodes(lambda_tr, z, self.color_coord, self.config)

    def redshift_bin_selection(
        self,
        z_true: FloatArray | float,
        lambda_tr: FloatArray | float,
        z_min: float,
        z_max: float,
    ) -> FloatArray:
        """Return analytic redshift-bin selection probability S_j(z | lambda_tr)."""
        return redshift_bin_selection_probability(
            z_true, lambda_tr, z_min, z_max, self.color_coord, self.config
        )


@timed
def fit_photoz_kernel_from_specz(
    z_spec: FloatArray,
    z_lam: FloatArray,
    lambda_obs: FloatArray,
    color_coord: ColorStretchCoordinate,
    *,
    lambda_pivot: float = 20.0,
    nu_t_bounds: tuple[float, float] = (2.05, 60.0),
    n_quad: int = 15,
    u_max: float = 6.0,
) -> PhotoZColorStretchConfig:
    """Calibrate the color-stretch Student-t photo-z kernel strictly from spectroscopic BCGs.

    Accepts only blind spectroscopic calibration observables (``z_spec``, ``z_lam``,
    ``lambda_obs``) and maximizes the exact Student-t log-likelihood over
    ``(mu_s, sigma_s_20, gamma_s, nu_t)``.

    Args:
        z_spec: Spectroscopic cluster redshifts, shape ``(n_spec,)``.
        z_lam: Observed optical cluster photometric redshifts, shape ``(n_spec,)``.
        lambda_obs: Observed cluster richnesses used as richness scale proxy, shape ``(n_spec,)``.
        color_coord: Standalone Fisher ``ColorStretchCoordinate`` mapping z -> s(z).
        lambda_pivot: Richness pivot for sigma_s(lambda) power law.
        nu_t_bounds: Lower and upper bounds on Student-t degrees of freedom nu_t.
        n_quad: Quadrature node count stored in the returned configuration.
        u_max: Symmetric quadrature half-width stored in the returned configuration.

    Returns:
        Fitted ``PhotoZColorStretchConfig`` validated with ``extra="forbid"``.

    Raises:
        ValueError: If input arrays have mismatched shapes, non-finite values,
            fewer than 10 calibration objects, or invalid bounds.
    """
    zs = np.asarray(z_spec, dtype=np.float64)
    zl = np.asarray(z_lam, dtype=np.float64)
    lo = np.asarray(lambda_obs, dtype=np.float64)
    if zs.ndim != 1 or zl.shape != zs.shape or lo.shape != zs.shape:
        raise ValueError("z_spec, z_lam, and lambda_obs must be 1D arrays of identical length")
    if zs.size < 10:
        raise ValueError(f"Need at least 10 spectroscopic clusters to fit photo-z kernel, got {zs.size}")
    if not (np.all(np.isfinite(zs)) and np.all(np.isfinite(zl)) and np.all(np.isfinite(lo))):
        raise ValueError("z_spec, z_lam, and lambda_obs must be finite")
    if np.any(lo <= 0.0):
        raise ValueError("lambda_obs must be strictly positive")
    if nu_t_bounds[0] <= 1.0 or nu_t_bounds[1] <= nu_t_bounds[0]:
        raise ValueError(f"Invalid nu_t_bounds: {nu_t_bounds}")

    ds = color_coord.delta_s(zl, zs)
    ln_lam_ratio = np.log(np.maximum(lo, 1.0) / float(lambda_pivot))

    mu0 = float(np.median(ds))
    mad = float(np.median(np.abs(ds - mu0)))
    sig0 = max(1.4826 * mad, 0.05)

    def _neg_loglik(theta: FloatArray) -> float:
        mu_s, ln_sig20, gamma_s, ln_nu = (
            float(theta[0]),
            float(theta[1]),
            float(theta[2]),
            float(theta[3]),
        )
        sig_i = np.exp(ln_sig20 + gamma_s * ln_lam_ratio)
        nu_t = math.exp(ln_nu)
        u_i = (ds - mu_s) / np.maximum(sig_i, 1e-8)
        ll = np.sum(stats.t.logpdf(u_i, df=nu_t) - np.log(np.maximum(sig_i, 1e-8)))
        if not np.isfinite(ll):
            return 1.0e12
        return float(-ll)

    x0 = np.array([mu0, math.log(sig0), -0.35, math.log(5.0)], dtype=np.float64)
    bounds = [
        (-2.0, 2.0),
        (math.log(1e-3), math.log(5.0)),
        (-1.5, 1.0),
        (math.log(nu_t_bounds[0]), math.log(nu_t_bounds[1])),
    ]
    res = optimize.minimize(_neg_loglik, x0, method="L-BFGS-B", bounds=bounds)
    mu_fit, ln_sig_fit, gamma_fit, ln_nu_fit = (float(v) for v in res.x)

    return PhotoZColorStretchConfig(
        mu_s=mu_fit,
        sigma_s_20=math.exp(ln_sig_fit),
        gamma_s=gamma_fit,
        nu_t=math.exp(ln_nu_fit),
        lambda_pivot=lambda_pivot,
        n_quad=n_quad,
        u_max=u_max,
    )


@timed
def photoz_quadrature_nodes(
    lambda_tr: float,
    z: float,
    color_coord: ColorStretchCoordinate,
    cfg: PhotoZColorStretchConfig,
) -> tuple[FloatArray, FloatArray]:
    """Generate Gauss-Legendre photo-z quadrature nodes (Delta z_q, w_q) for A_lambda^3D.

    Each standardized Student-t node u_q in ``[-u_max, +u_max]`` is mapped back
    to redshift offset via ``Delta z_q = s^{-1}(s(z) + mu_s + sigma_s(lambda_tr) * u_q) - z``.

    Args:
        lambda_tr: Intrinsic richness lambda_tr (> 0).
        z: True cluster redshift.
        color_coord: Standalone Fisher ``ColorStretchCoordinate``.
        cfg: Validated ``PhotoZColorStretchConfig``.

    Returns:
        Tuple ``(dz_nodes, weights)`` of 1D arrays of length ``cfg.n_quad`` with
        ``sum(weights) == 1.0``.
    """
    gl_x, gl_w = np.polynomial.legendre.leggauss(cfg.n_quad)
    u_nodes = cfg.u_max * gl_x
    raw_w = gl_w * stats.t.pdf(u_nodes, df=cfg.nu_t)
    weights = np.asarray(raw_w / np.sum(raw_w), dtype=np.float64)

    sig_s = float(cfg.sigma_s_20 * (max(float(lambda_tr), 1.0) / cfg.lambda_pivot) ** cfg.gamma_s)
    s_center = float(color_coord.s_of_z(float(z)))
    s_nodes = s_center + cfg.mu_s + sig_s * u_nodes
    dz_nodes = np.asarray(color_coord.z_of_s(s_nodes) - float(z), dtype=np.float64)
    return dz_nodes, weights


@timed
def redshift_bin_selection_probability(
    z_true: FloatArray | float,
    lambda_tr: FloatArray | float,
    z_min: float,
    z_max: float,
    color_coord: ColorStretchCoordinate,
    cfg: PhotoZColorStretchConfig,
) -> FloatArray:
    """Compute the exact analytic Student-t redshift-bin selection probability S_j(z | lambda_tr).

    Evaluates:

        S_j(z | lambda_tr) = F_{t, nu_t}((s(z_max) - s(z) - mu_s) / sigma_s)
                           - F_{t, nu_t}((s(z_min) - s(z) - mu_s) / sigma_s).

    Args:
        z_true: True cluster redshift(s).
        lambda_tr: Intrinsic richness value(s), broadcastable with ``z_true``.
        z_min: Lower redshift bin edge (may be ``-inf`` for an open lower edge).
        z_max: Upper redshift bin edge (may be ``+inf`` for an open upper edge).
        color_coord: Standalone Fisher ``ColorStretchCoordinate``.
        cfg: Validated ``PhotoZColorStretchConfig``.

    Returns:
        Selection probability S_j(z | lambda_tr) in ``[0, 1]``.

    Raises:
        ValueError: If ``z_max < z_min``.
    """
    if z_max < z_min:
        raise ValueError(f"z_max ({z_max}) must be >= z_min ({z_min})")

    z_a = np.asarray(z_true, dtype=np.float64)
    lam_a = np.maximum(np.asarray(lambda_tr, dtype=np.float64), 1.0)
    s_z = color_coord.s_of_z(z_a)
    sig_s = cfg.sigma_s_20 * np.power(lam_a / cfg.lambda_pivot, cfg.gamma_s)

    if math.isinf(z_max) and z_max > 0.0:
        cdf_hi = np.ones(np.broadcast(s_z, sig_s).shape, dtype=np.float64)
    else:
        u_hi = (float(color_coord.s_of_z(float(z_max))) - s_z - cfg.mu_s) / sig_s
        cdf_hi = np.asarray(stats.t.cdf(u_hi, df=cfg.nu_t), dtype=np.float64)

    if math.isinf(z_min) and z_min < 0.0:
        cdf_lo = np.zeros(np.broadcast(s_z, sig_s).shape, dtype=np.float64)
    else:
        u_lo = (float(color_coord.s_of_z(float(z_min))) - s_z - cfg.mu_s) / sig_s
        cdf_lo = np.asarray(stats.t.cdf(u_lo, df=cfg.nu_t), dtype=np.float64)

    return np.asarray(np.clip(cdf_hi - cdf_lo, 0.0, 1.0), dtype=np.float64)
