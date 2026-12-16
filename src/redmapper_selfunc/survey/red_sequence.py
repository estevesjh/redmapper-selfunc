"""Survey red-sequence characteristic magnitude m*(z) and color coordinate s(z)."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.special import erf

FloatArray = NDArray[np.float64]

_DES_Y3_Z_KNOTS = np.array(
    [
        0.01, 0.06, 0.11, 0.16, 0.21, 0.26, 0.31, 0.36,
        0.41, 0.46, 0.51, 0.56, 0.61, 0.66, 0.71, 0.76,
        0.81, 0.86, 0.91, 0.96, 1.01, 1.06, 1.11, 1.16,
    ],
    dtype=np.float64,
)
_DES_Y3_MSTAR_Z_KNOTS = np.array(
    [
        10.74893, 14.70177, 16.06766, 16.91499, 17.56077, 18.08112, 18.50852, 18.88520,
        19.19194, 19.46509, 19.69913, 19.93555, 20.14125, 20.35270, 20.54514, 20.70974,
        20.85534, 20.99610, 21.12766, 21.25581, 21.39377, 21.52860, 21.65856, 21.78965,
    ],
    dtype=np.float64,
)
_DES_Y3_MSTAR_SPLINE = CubicSpline(_DES_Y3_Z_KNOTS, _DES_Y3_MSTAR_Z_KNOTS, extrapolate=True)


def des_y3_mstar_z(z: FloatArray | float) -> FloatArray:
    """Evaluate DES Y3 z-band characteristic apparent magnitude m*(z)."""
    z_arr = np.asarray(z, dtype=np.float64)
    return np.asarray(_DES_Y3_MSTAR_SPLINE(np.clip(z_arr, 0.01, 1.16)), dtype=np.float64)


def load_color_coord_table(
    path: str | Path,
    *,
    n_color_slices: int = 96,
    z_min: float = 0.10,
    z_max: float = 0.90,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Load the red-sequence color-coordinate table s(z) from HDF5 or NPZ.

    Args:
        path: Path to ``color_coord.h5`` or ``colour_coord.npz``.
        n_color_slices: Number of uniform slices in s(z) between ``z_min`` and ``z_max``.
        z_min: Lower redshift edge of the color-slice grid.
        z_max: Upper redshift edge of the color-slice grid.

    Returns:
        Tuple ``(z_grid, s_grid, s_slice_edges, s_mid_list)``.
    """
    p = Path(path)
    if p.suffix in (".h5", ".hdf5"):
        with h5py.File(p, "r") as f:
            z_grid = np.asarray(f["z"], dtype=np.float64)
            s_grid = np.asarray(f["s"], dtype=np.float64)
    else:
        d = np.load(p)
        z_grid = np.asarray(d["z"], dtype=np.float64)
        s_grid = np.asarray(d["s"], dtype=np.float64)

    s_min = float(np.interp(z_min, z_grid, s_grid))
    s_max = float(np.interp(z_max, z_grid, s_grid))
    s_edges = np.linspace(s_min, s_max, n_color_slices + 1, dtype=np.float64)
    s_mid = 0.5 * (s_edges[:-1] + s_edges[1:])
    return z_grid, s_grid, s_edges, s_mid


def interp_color_coord(z: FloatArray | float, z_grid: FloatArray, s_grid: FloatArray) -> FloatArray:
    """Interpolate red-sequence color coordinate s(z) with linear endpoint extrapolation."""
    z_a = np.asarray(z, dtype=np.float64)
    out = np.asarray(np.interp(z_a, z_grid, s_grid), dtype=np.float64)
    lo = z_a < z_grid[0]
    if np.any(lo):
        slope_lo = (s_grid[1] - s_grid[0]) / (z_grid[1] - z_grid[0])
        out = np.where(lo, s_grid[0] + slope_lo * (z_a - z_grid[0]), out)
    hi = z_a > z_grid[-1]
    if np.any(hi):
        slope_hi = (s_grid[-1] - s_grid[-2]) / (z_grid[-1] - z_grid[-2])
        out = np.where(hi, s_grid[-1] + slope_hi * (z_a - z_grid[-1]), out)
    return out


def color_offset_to_band(Delta_s: FloatArray) -> NDArray[np.int8]:
    """Map dimensionless color offset Delta s to disjoint band index in {0, 1, 2, 3} or -1."""
    band = np.full(len(Delta_s), -1, dtype=np.int8)
    ads = np.abs(Delta_s)
    band[ads <= 1.10] = 0
    band[(Delta_s >= -2.75) & (Delta_s < -1.10)] = 1
    band[(Delta_s > 1.10) & (Delta_s <= 2.75)] = 2
    band[(ads > 2.75) & (ads <= 5.78)] = 3
    return band


def color_1h_bands_from_logits(
    logit_f_blue_mid: float,
    logit_f_red_mid: float,
    logit_f_far_wing: float,
    Delta_s_widths: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Convert 1-halo color-band logits into normalized band probabilities and densities.

    Returns:
        Tuple ``(probs_all, band_density)`` where ``sum(probs_all) == 1`` and
        ``band_density = probs_all / Delta_s_widths`` has units of per unit s.
    """
    logits = np.array([0.0, float(logit_f_blue_mid), float(logit_f_red_mid), float(logit_f_far_wing)], dtype=np.float64)
    logits -= logits.max()
    w_raw = np.exp(logits)
    probs_all = w_raw / max(float(np.sum(w_raw)), 1e-12)
    band_density = probs_all / np.asarray(Delta_s_widths, dtype=np.float64)
    return probs_all, band_density


def sigma_s_from_color_logits(
    logit_f_blue_mid: float,
    logit_f_red_mid: float,
    logit_f_far_wing: float,
    Delta_s_widths: FloatArray,
) -> float:
    """Recover the continuous-Gaussian color width sigma_s from fitted 1-halo color logits."""
    probs_all, _ = color_1h_bands_from_logits(
        logit_f_blue_mid, logit_f_red_mid, logit_f_far_wing, Delta_s_widths
    )
    f_rs_1h = float(np.sum(probs_all[:3]))
    f_core = float(np.clip(probs_all[0] / max(f_rs_1h, 0.5), 0.55, 0.92))
    sig_s = 0.85
    for _ in range(3):
        u_e = 1.10 / (math.sqrt(2.0) * sig_s)
        err = math.erf(u_e) - f_core
        derr = -(2.0 / math.sqrt(math.pi)) * math.exp(-u_e * u_e) * (u_e / sig_s)
        sig_s = float(np.clip(sig_s - err / min(derr, -1e-6), 0.45, 1.40))
    return sig_s


def gaussian_band_densities(
    Delta_s: FloatArray,
    sigma_s: float,
    Delta_s_widths: FloatArray,
) -> FloatArray:
    """Project a Gaussian color profile centered at Delta_s onto the 4 disjoint color bands."""
    inv = 1.0 / (math.sqrt(2.0) * float(sigma_s))

    def _cdf(edge: float) -> FloatArray:
        return np.asarray(0.5 * (1.0 + erf((edge - Delta_s) * inv)), dtype=np.float64)

    p0 = (_cdf(1.10) - _cdf(-1.10)) / float(Delta_s_widths[0])
    p1 = (_cdf(-1.10) - _cdf(-2.75)) / float(Delta_s_widths[1])
    p2 = (_cdf(2.75) - _cdf(1.10)) / float(Delta_s_widths[2])
    p3 = ((_cdf(-2.75) - _cdf(-5.78)) + (_cdf(5.78) - _cdf(2.75))) / float(Delta_s_widths[3])
    return np.column_stack([p0, p1, p2, p3])
