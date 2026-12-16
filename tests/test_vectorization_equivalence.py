"""Numerical equivalence tests for Numba, batching, caching, and BLAS vectorization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from clenspy.selection.miscentering_kernel import miscentered_sigma
from scipy.interpolate import CubicSpline

from redmapper_selfunc.richness_field.member_richness_inference import _vectorized_inv_cdf
from redmapper_selfunc.richness_field.radial_richness_profile import (
    _einasto_aperture_batch_numba,
    _einasto_aperture_batch_numpy,
    _laguerre_gamma2_nodes,
    einasto_3d_norm,
    einasto_annular_profile,
    einasto_aperture_normalized_profile_batch,
    einasto_proj_point,
    eval_radial_profile,
    eval_radial_profile_batch,
)
from redmapper_selfunc.selection.sightline_kernel import (
    _solve_truncated_log_mean_numpy,
    eval_sightline_kernel_params,
    solve_truncated_log_mean,
)
from redmapper_selfunc.utils.config_io import load_analysis_config


def _make_synthetic_bin() -> dict[str, object]:
    rng = np.random.default_rng(12345)
    n_rings = 11
    n_dsb = 4
    n_cell = n_rings * n_dsb
    x_edges = np.array([0.2, 0.35, 0.5, 0.7, 0.85, 1.0, 1.4, 2.0, 3.0, 4.5, 7.0, 10.0], dtype=np.float64)
    rlam_med = 0.82
    r_lo = x_edges[:-1] * rlam_med
    r_hi = x_edges[1:] * rlam_med
    r_mid = np.sqrt(r_lo * r_hi)
    x_mid = np.sqrt(x_edges[:-1] * x_edges[1:])
    area_med = np.pi * (r_hi ** 2 - r_lo ** 2)

    a_mat = rng.normal(size=(n_cell, n_cell)) * 0.05
    c_ab = a_mat @ a_mat.T + 0.08 * np.eye(n_cell)
    c_tot = c_ab + 0.04 * np.eye(n_cell)
    c0_ab = rng.uniform(0.02, 0.12, size=n_cell)
    c0_tot = c0_ab + rng.uniform(0.01, 0.05, size=n_cell)

    return {
        "lob_mean": 28.5,
        "rlam_med": rlam_med,
        "r_in_med": 0.2 * rlam_med,
        "r_lo": r_lo,
        "r_hi": r_hi,
        "r_mid": r_mid,
        "x_mid": x_mid,
        "wp_mid": 15.0 * (r_mid ** -0.8),
        "area_med": area_med,
        "n_bg_ds": np.array([0.12, 0.18, 0.19, 0.35], dtype=np.float64),
        "pi_base": np.array([0.14, 0.11, 0.10, 0.05], dtype=np.float64),
        "lam_rnd": 4.2,
        "var_rnd_tot": 9.5,
        "var_rnd_ab": 6.2,
        "var_rnd_ab_det": 5.8,
        "C_rnd_tot": c_tot,
        "C_rnd_ab": c_ab,
        "C_rnd_ab_det": c_ab,
        "c0_rnd_tot": c0_tot,
        "c0_rnd_ab": c0_ab,
        "c0_rnd_ab_det": c0_ab * 0.95,
        "f_env": 1.15,
        "f_env_clust": 1.10,
    }


def test_einasto_numba_vs_numpy_and_clenspy() -> None:
    r_lo = np.array([0.16, 0.28, 0.42, 0.60, 0.72, 0.85, 1.15, 1.65, 2.50, 3.80, 5.80], dtype=np.float64)
    r_hi = np.array([0.28, 0.42, 0.60, 0.72, 0.85, 1.15, 1.65, 2.50, 3.80, 5.80, 8.20], dtype=np.float64)
    r_s_arr = np.array([0.18, 0.25, 0.35, 0.48], dtype=np.float64)
    r_t_arr = np.array([0.90, 1.35, 1.85, 2.60], dtype=np.float64)

    for f_mis in (0.0, 0.28):
        mix_nb, cen_nb, mis_nb, fin_nb = einasto_aperture_normalized_profile_batch(
            r_lo, r_hi, 0.85, 0.16, r_s_arr, r_t_arr, 0.22, f_mis, 0.15, laguerre_order=4, use_numba=True
        )
        mix_np, cen_np, mis_np, fin_np = einasto_aperture_normalized_profile_batch(
            r_lo, r_hi, 0.85, 0.16, r_s_arr, r_t_arr, 0.22, f_mis, 0.15, laguerre_order=4, use_numba=False
        )
        assert np.max(np.abs(mix_nb - mix_np)) < 1e-12
        assert np.max(np.abs(cen_nb - cen_np)) < 1e-12
        assert np.max(np.abs(mis_nb - mis_np)) < 1e-12
        assert np.max(np.abs(fin_nb - fin_np)) < 1e-12

    # Direct comparison against CLensPy miscentered_sigma on one knot
    r_s, r_t, alpha_e, f_mis, sigma_mis = 0.25, 1.35, 0.22, 0.28, 0.15
    sig_mix, sig_cen, sig_mis = einasto_annular_profile(r_lo, r_hi, r_s, r_t, alpha_e, f_mis, sigma_mis)
    norm3d = max(einasto_3d_norm(r_s, r_t, alpha_e), 1e-30)
    r_mid = np.sqrt(np.maximum(r_lo * r_hi, 1e-12))

    def _fn_x(x_in: np.ndarray) -> np.ndarray:
        return einasto_proj_point(np.asarray(x_in, dtype=np.float64) * r_s, r_s, r_t, alpha_e) / norm3d

    lag_t, lag_w = _laguerre_gamma2_nodes(4)
    ref_mis = np.zeros_like(r_lo)
    for t_val, wt in zip(lag_t, lag_w, strict=True):
        ref_mis += wt * miscentered_sigma(_fn_x, r_mid / r_s, (float(t_val) * sigma_mis) / r_s, n_nodes=14)
    assert np.max(np.abs(sig_mis - ref_mis)) < 1e-12
    assert np.max(np.abs(sig_mix - ((1.0 - f_mis) * sig_cen + f_mis * ref_mis))) < 1e-12
    assert _einasto_aperture_batch_numba is not None
    assert _einasto_aperture_batch_numpy is not None


def test_solve_truncated_log_mean_numba_vs_numpy() -> None:
    rng = np.random.default_rng(7)
    lmin = rng.choice([0.0, 2.0, 5.0], size=(64, 32))
    mu_2h = lmin + np.exp(rng.uniform(np.log(0.15), np.log(80.0), size=(64, 32)))
    a_loc = np.exp(rng.uniform(np.log(0.06), np.log(8.0), size=(64, 32)))
    sig = rng.uniform(0.10, 1.35, size=(64, 32))

    got_nb = solve_truncated_log_mean(mu_2h, a_loc, sig, lmin, use_numba=True)
    got_np = _solve_truncated_log_mean_numpy(mu_2h, a_loc, sig, lmin)
    assert got_nb.shape == got_np.shape
    assert np.max(np.abs(got_nb - got_np) / np.maximum(np.abs(got_np), 1.0)) < 1e-12


def test_eval_radial_profile_batch_vs_scalar(repo_root: Path) -> None:
    b = _make_synthetic_bin()
    _, params = load_analysis_config(repo_root / "configs/des_y3_fiducial.yaml")
    l1_knots = np.array([0.35, 1.0, 4.5, 12.0, 28.0, 75.0], dtype=np.float64)
    bh_spline = CubicSpline(np.log(np.array([1.0, 5.0, 20.0, 80.0, 300.0])), np.array([0.45, 0.72, 1.0, 1.48, 2.10]))
    prof_p = {
        "r_s_lambda20_hiMpc": 0.24,
        "beta_r_s": 0.35,
        "r_t_lambda20_hiMpc": 1.60,
        "alpha_einasto": 0.22,
        "f_mis": 0.25,
        "tau_mis": 0.18,
        "logit_f_blue_mid": -1.2,
        "logit_f_red_mid": -1.1,
        "logit_f_far_wing": -2.4,
        "A2h_20": 0.032,
        "beta_2h": 0.38,
        "p_perc": 0.35,
        "sigma_profile_shape": 0.12,
        "alpha_2h": 1.0,
    }

    for use_rho in (False, True):
        base_b, c1_b, c2_b, ctot_b, sel_b, in02_b, fd_b = eval_radial_profile_batch(
            b, l1_knots, prof_p, bh_spline, params, use_rho_scaling=use_rho, compute_cov=True
        )
        base_nc, _, _, _, sel_nc, in02_nc, fd_nc = eval_radial_profile_batch(
            b, l1_knots, prof_p, bh_spline, params, use_rho_scaling=use_rho, compute_cov=False
        )
        assert np.max(np.abs(base_b - base_nc)) < 1e-14
        assert np.max(np.abs(sel_b - sel_nc)) < 1e-14
        assert np.max(np.abs(in02_b - in02_nc)) < 1e-14
        assert abs(fd_b - fd_nc) < 1e-14

        for j, lv in enumerate(l1_knots):
            base_s, c1_s, c2_s, ctot_s, sel_s, in02_s, fd_s = eval_radial_profile(
                b, float(lv), prof_p, bh_spline, params, use_rho_scaling=use_rho, compute_cov=True
            )
            assert np.max(np.abs(base_b[j] - base_s)) < 1e-12
            assert np.max(np.abs(c1_b[j] - c1_s)) < 1e-12
            assert np.max(np.abs(c2_b[j] - c2_s)) < 1e-12
            assert np.max(np.abs(ctot_b[j] - ctot_s)) < 1e-12
            assert np.max(np.abs(sel_b[j] - sel_s)) < 1e-12
            assert abs(float(in02_b[j]) - in02_s) < 1e-12
            assert abs(fd_b - fd_s) < 1e-12


def test_sightline_kernel_table_vs_exact(repo_root: Path) -> None:
    _, params = load_analysis_config(repo_root / "configs/des_y3_fiducial.yaml")
    sel_p = {
        "lambda_lss_lambda20": 3.4,
        "beta_mu_2h": 0.54,
        "sigma_ln_lambda_2h_lambda20": 0.62,
        "gamma_sigma_2h": 0.04,
        "beta_local_env": 0.24,
    }

    def lam_rnd_fn(lob: np.ndarray | float) -> np.ndarray:
        x = np.maximum(np.asarray(lob, dtype=np.float64), 1.0)
        return 3.8 * ((x / 20.0) ** 0.38)

    def dln_lrnd_fn(lob: np.ndarray | float) -> np.ndarray:
        return np.full_like(np.asarray(lob, dtype=np.float64), 0.38)

    def predict_var_dlam(l1: np.ndarray, mu2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v_l2 = 1.6 * mu2 + 0.22 * (mu2 ** 2)
        d_lam = v_l2 / np.maximum(mu2, 0.1)
        eta_r = np.clip(0.18 + 0.04 * np.log(np.maximum(l1, 1.0) / 20.0), 0.05, 0.45)
        return v_l2, d_lam, eta_r

    xi_bundle = {"f_mis": 0.25, "tau_mis": 0.18, "predict_var_dlam": predict_var_dlam}
    l1_test = np.geomspace(0.08, 400.0, 1024, dtype=np.float64).reshape(16, 64)

    for ret_det in (False, True):
        ex = eval_sightline_kernel_params(
            l1_test,
            sel_p,
            params,
            lam_rnd_fn=lam_rnd_fn,
            dln_lrnd_fn=dln_lrnd_fn,
            xi_bundle=xi_bundle,
            return_det_mean=ret_det,
            use_table=False,
        )
        tb = eval_sightline_kernel_params(
            l1_test,
            sel_p,
            params,
            lam_rnd_fn=lam_rnd_fn,
            dln_lrnd_fn=dln_lrnd_fn,
            xi_bundle=xi_bundle,
            return_det_mean=ret_det,
            use_table=True,
            cache_tag="unit_test",
        )
        for arr_ex, arr_tb in zip(ex, tb, strict=True):
            rel = np.max(np.abs(arr_tb - arr_ex) / np.maximum(np.abs(arr_ex), 1e-6))
            assert rel < 1e-5, f"SightlineKernelTable rel err {rel:.3e} >= 1e-5 (ret_det={ret_det})"


def test_blas_quadratic_form_and_vectorized_inv_cdf() -> None:
    rng = np.random.default_rng(99)
    res = rng.normal(size=(64, 48, 44))
    a_m = rng.normal(size=(44, 44))
    c_inv = a_m @ a_m.T + np.eye(44)
    q_ein = np.einsum("mgk,kl,mgl->mg", res, c_inv, res)
    q_blas = np.sum((res @ c_inv) * res, axis=-1)
    assert np.max(np.abs(q_blas - q_ein) / np.maximum(np.abs(q_ein), 1.0)) < 1e-12

    r2 = rng.normal(size=(128, 44))
    q2_ein = np.einsum("ij,jk,ik->i", r2, c_inv, r2)
    q2_blas = np.sum((r2 @ c_inv) * r2, axis=-1)
    assert np.max(np.abs(q2_blas - q2_ein) / np.maximum(np.abs(q2_ein), 1.0)) < 1e-12

    # Vectorized inverse CDF including flat plateaus and boundaries
    n_rows, n_g = 256, 96
    w = rng.exponential(scale=1.0, size=(n_rows, n_g))
    w[:10, :5] = 0.0  # leading zeros
    w[10:20, 40:50] = 0.0  # interior plateau
    cdf = np.cumsum(w, axis=1)
    cdf /= cdf[:, -1:]
    x = np.linspace(0.08, 120.0, n_g)[None, :] * rng.uniform(0.5, 1.5, size=(n_rows, 1))
    u = rng.uniform(0.0, 1.0, size=n_rows)
    u[0] = 0.0
    u[1] = 1.0
    u[2] = cdf[2, 0] * 0.5
    ref = np.array([np.interp(u[i], cdf[i], x[i]) for i in range(n_rows)])
    got = _vectorized_inv_cdf(u, cdf, x)
    assert np.max(np.abs(got - ref)) < 1e-12

    ref_med = np.array([np.interp(0.50, cdf[i], x[i]) for i in range(n_rows)])
    got_med = _vectorized_inv_cdf(0.50, cdf, x)
    assert np.max(np.abs(got_med - ref_med)) < 1e-12
