"""Tests for aperture window kernels, percolation, and sightline kernel math."""

from __future__ import annotations

import numpy as np

from redmapper_selfunc.kernels.aperture_window import build_lam_rnd_spline, gl_lambda_1h_nodes
from redmapper_selfunc.selection.percolation import outer_percolation_window, percolation_survival
from redmapper_selfunc.selection.sightline_kernel import (
    solve_truncated_log_mean,
    truncated_detected_mean_2h,
)
from redmapper_selfunc.utils.model_parameters import PercolationParams


def test_lam_rnd_spline_positive_and_smooth() -> None:
    bins = [
        {"lob_mean": 7.5, "lam_rnd": 2.0},
        {"lob_mean": 15.0, "lam_rnd": 3.0},
        {"lob_mean": 30.0, "lam_rnd": 4.2},
        {"lob_mean": 70.0, "lam_rnd": 6.5},
    ]
    lam_rnd_fn, dln_fn = build_lam_rnd_spline(bins)
    vals = lam_rnd_fn(np.array([5.0, 20.0, 100.0]))
    slopes = dln_fn(np.array([5.0, 20.0, 100.0]))
    assert np.all(vals > 0.0)
    assert np.all(np.diff(vals) > 0.0)
    assert np.all((slopes >= 0.35) & (slopes <= 1.00))


def test_outer_percolation_window_unit_inside_aperture() -> None:
    x_mid = np.array([0.3, 0.8, 1.2, 3.0, 10.0])
    w = outer_percolation_window(x_mid, lam_ob_mean=20.0, p_perc=0.25, perc=PercolationParams())
    assert np.allclose(w[:2], 1.0)
    assert w[2] < 1.0
    assert w[4] > w[2]


def test_percolation_survival_monotonic() -> None:
    s = percolation_survival(20.0, np.array([1.0, 10.0, 50.0, 120.0]), 3.0, PercolationParams())
    assert s[0] == 1.0
    assert np.all(np.diff(s) <= 0.0)


def test_truncated_log_mean_inversion() -> None:
    mu_target = np.array([3.0, 6.0, 12.0])
    a_loc = np.array([0.4, 0.6, 0.8])
    sig = np.array([0.55, 0.65, 0.70])
    mu_y2 = solve_truncated_log_mean(mu_target, a_loc, sig, lam_min=0.0)
    det_mean = truncated_detected_mean_2h(np.array([20.0, 30.0, 50.0]), mu_y2, sig, a_loc)
    assert np.allclose(det_mean, mu_target, rtol=1e-2)


def test_gl_lambda_1h_nodes_integrate_constant() -> None:
    l1, dl1 = gl_lambda_1h_nodes(25.0, l1_lo=1.0, order=24)
    assert np.isclose(float(np.sum(dl1)), 24.0, rtol=1e-10)
