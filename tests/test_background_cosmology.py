"""Tests for Layer 1 CLensPy cosmology façade and projected NFW helpers."""

from __future__ import annotations

import numpy as np

from redmapper_selfunc.cosmology.background import (
    get_cosmology_bundle,
    halo_bias_spline_lambda_1h,
    nfw_projected_f_and_g,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig


def test_nfw_projected_f_and_g_continuity() -> None:
    x = np.array([0.5, 0.999, 1.0, 1.001, 2.5], dtype=np.float64)
    f, g = nfw_projected_f_and_g(x)
    assert np.all(np.isfinite(f))
    assert np.all(np.isfinite(g))
    assert np.isclose(f[2], 1.0 / 3.0, rtol=1e-4)
    assert np.all(np.diff(g) > 0.0)


def test_clenspy_cosmology_bundle() -> None:
    cfg = CosmologyConfig(H0=70.0, Omega_m0=0.286, Omega_b0=0.050, sigma_8=0.80, n_s=0.96)
    bundle = get_cosmology_bundle(cfg)
    chi = bundle.chi_hiMpc(np.array([0.2, 0.5]))
    assert chi.shape == (2,)
    assert 500.0 < chi[0] < 700.0
    assert chi[1] > chi[0]

    wp = bundle.wp_lin_hiMpc(np.array([1.0, 5.0, 15.0]), 0.35)
    assert wp.shape == (3,)
    assert wp[0] > wp[1] > wp[2] > 0.0

    spl, bh_20, beta_bh = halo_bias_spline_lambda_1h(bundle, 0.35)
    assert 1.5 < bh_20 < 4.5
    assert 0.1 < beta_bh < 0.8
    assert np.isclose(float(spl(np.log(20.0))), 1.0, rtol=1e-3)
