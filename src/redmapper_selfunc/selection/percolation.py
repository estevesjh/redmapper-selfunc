"""Rank-percolation survival factor S_perc and outer exclusion window w_perc."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from redmapper_selfunc.kernels.aperture_window import outer_percolation_window
from redmapper_selfunc.utils.model_parameters import PercolationParams

FloatArray = NDArray[np.float64]

__all__ = ["outer_percolation_window", "percolation_survival"]


def percolation_survival(
    lam_1h: FloatArray | float,
    lam_2h: FloatArray | float,
    lam_rnd: float,
    perc: PercolationParams,
    *,
    k_perc_override: float | None = None,
) -> FloatArray:
    """Rank-percolation survival probability S_perc(lambda_1h, lambda_2h).

    Suppresses sightlines where the projected richness lambda_2h exceeds the
    background-shifted survival scale relative to the host richness lambda_1h.
    """
    k_perc = perc.percolation_steepness if k_perc_override is None else float(k_perc_override)
    l2_arr = np.asarray(lam_2h, dtype=np.float64)
    if k_perc <= 0.0:
        return np.ones_like(l2_arr)
    exc = np.maximum(l2_arr - perc.percolation_bkg_coeff * float(lam_rnd), 0.0)
    scale = float(k_perc) * np.maximum(np.asarray(lam_1h, dtype=np.float64), 1.0)
    return np.exp(-np.minimum((exc / scale) ** perc.percolation_power_index, 40.0))
