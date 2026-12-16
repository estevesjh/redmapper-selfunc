"""redMaPPer aperture radius R_lambda(lambda, z) and scaled-radius ring geometry."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def R_lambda_hiMpc(lam: FloatArray | float, z: FloatArray | float) -> FloatArray:
    """Comoving redMaPPer richness radius R_lambda in h^-1 Mpc.

    Follows the Rykoff et al. (2014) physical radius 1.0 h^-1 Mpc (lambda/100)^0.2
    multiplied by (1 + z) to convert to comoving coordinates.
    """
    lam_a = np.asarray(lam, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)
    return np.asarray((1.0 + z_a) * np.power(np.maximum(lam_a, 1e-6) / 100.0, 0.2), dtype=np.float64)


def effective_ring_bounds_hiMpc(
    R_lam_hiMpc_val: FloatArray | float,
    x_edges: FloatArray,
    R_min_hiMpc: float = 0.20,
    R_max_hiMpc: float = 30.00,
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Compute gated comoving annular bounds ``[R_lo, R_hi]`` and validity mask.

    Guards against inverted outer rings (``R_lo >= R_hi``) at high redshift or
    high richness when ``x_lo * R_lambda > R_max_hiMpc``.
    """
    r_lam = np.asarray(R_lam_hiMpc_val, dtype=np.float64)
    xe = np.asarray(x_edges, dtype=np.float64)
    if r_lam.ndim == 0:
        r_lo = np.maximum(xe[:-1] * float(r_lam), float(R_min_hiMpc))
        r_hi = np.minimum(xe[1:] * float(r_lam), float(R_max_hiMpc))
    else:
        r_lo = np.maximum(xe[:-1][None, :] * r_lam[:, None], float(R_min_hiMpc))
        r_hi = np.minimum(xe[1:][None, :] * r_lam[:, None], float(R_max_hiMpc))
    valid = r_hi > (r_lo + 1e-6)
    r_hi_safe = np.where(valid, r_hi, r_lo)
    return r_lo, r_hi_safe, valid


def annular_areas_hiMpc2(r_lo: FloatArray, r_hi: FloatArray, valid: NDArray[np.bool_] | None = None) -> FloatArray:
    """Compute comoving annular areas pi * (R_hi^2 - R_lo^2) in h^-2 Mpc^2."""
    area = math.pi * np.maximum(r_hi ** 2 - r_lo ** 2, 0.0)
    if valid is not None:
        return np.where(valid, area, 0.0)
    return area
