"""Truncated 3D Einasto + CLensPy mis-centering + 2-halo baseline + Schur covariance.

Strictly blind: operates exclusively on ``FullSkyRichnessStack`` optical observables.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from clenspy.selection.miscentering_kernel import miscentered_sigma
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from redmapper_selfunc.cosmology.background import (
    CosmologyBundle,
    get_cosmology_bundle,
    halo_bias_spline_lambda_1h,
)
from redmapper_selfunc.kernels.aperture_window import pmem_color_quadrature
from redmapper_selfunc.kernels.limber_projection import annular_auto_integral
from redmapper_selfunc.selection.percolation import outer_percolation_window
from redmapper_selfunc.survey.aperture import effective_ring_bounds_hiMpc
from redmapper_selfunc.survey.red_sequence import color_1h_bands_from_logits, sigma_s_from_color_logits
from redmapper_selfunc.utils.data_products import FullSkyRichnessStack
from redmapper_selfunc.utils.model_parameters import SelectionModelParams
from redmapper_selfunc.utils.run_config import AnalysisConfig, RedshiftBinSpec
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_GL_L_NODES, _GL_L_WTS = leggauss(16)
_GL_R_NODES, _GL_R_WTS = leggauss(6)
_LAG_CACHE: dict[int, tuple[FloatArray, FloatArray]] = {}


def _laguerre_gamma2_nodes(order: int) -> tuple[FloatArray, FloatArray]:
    cached = _LAG_CACHE.get(order)
    if cached is None:
        t_nodes, w_raw = laggauss(order)
        wts = w_raw * t_nodes
        wts /= np.sum(wts)
        cached = (t_nodes, wts)
        _LAG_CACHE[order] = cached
    return cached


def einasto_proj_point(R_vals: FloatArray, r_s: float, r_t: float, alpha_e: float) -> FloatArray:
    """Projected 3D-truncated Einasto profile Sigma(R) for r <= r_t (unnormalized)."""
    r_a = np.atleast_1d(np.asarray(R_vals, dtype=np.float64))
    out = np.zeros_like(r_a)
    m = r_a < float(r_t)
    if not np.any(m):
        return out
    u = 0.5 * (_GL_L_NODES + 1.0)
    wu = 0.5 * _GL_L_WTS
    l_max = np.sqrt(np.maximum(float(r_t) ** 2 - r_a[m] ** 2, 0.0))
    l_grid = l_max[:, None] * (u[None, :] ** 2)
    dl_du = l_max[:, None] * (2.0 * u[None, :])
    r3 = np.maximum(np.sqrt(r_a[m][:, None] ** 2 + l_grid ** 2), 1e-4)
    rho = np.exp(-(2.0 / float(alpha_e)) * ((r3 / float(r_s)) ** float(alpha_e) - 1.0))
    out[m] = 2.0 * np.sum(rho * dl_du * wu[None, :], axis=1)
    return out


def einasto_3d_norm(r_s: float, r_t: float, alpha_e: float) -> float:
    """Exact 3D integral 4*pi int_0^{r_t} r^2 rho(r) dr via Gauss-Legendre quadrature."""
    u = 0.5 * (_GL_L_NODES + 1.0)
    wu = 0.5 * _GL_L_WTS
    r = float(r_t) * (u ** 2)
    dr = float(r_t) * (2.0 * u) * wu
    rho = np.exp(-(2.0 / float(alpha_e)) * ((np.maximum(r, 1e-4) / float(r_s)) ** float(alpha_e) - 1.0))
    return float(4.0 * math.pi * np.sum((r ** 2) * rho * dr))


def einasto_annular_profile(
    r_lo: FloatArray,
    r_hi: FloatArray,
    r_s: float,
    r_t: float,
    alpha_e: float,
    f_mis: float,
    sigma_mis: float,
    *,
    laguerre_order: int = 4,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Unit-normalized annular-averaged mis-centered truncated Einasto surface density [h^2 Mpc^-2]."""
    norm3d = max(einasto_3d_norm(r_s, r_t, alpha_e), 1e-30)
    n_b = len(r_lo)
    sig_cen = np.zeros(n_b, dtype=np.float64)
    for k in range(n_b):
        r0 = float(r_lo[k])
        r1 = float(r_hi[k])
        r1_eff = min(r1, float(r_t))
        if r1_eff <= r0:
            continue
        rm = 0.5 * (r1_eff + r0) + 0.5 * (r1_eff - r0) * _GL_R_NODES
        wm = 0.5 * (r1_eff - r0) * _GL_R_WTS * 2.0 * rm / max(r1 ** 2 - r0 ** 2, 1e-12)
        sig_cen[k] = float(np.sum(wm * einasto_proj_point(rm, r_s, r_t, alpha_e))) / norm3d

    if f_mis <= 1e-5 or sigma_mis <= 1e-4:
        return sig_cen, sig_cen, sig_cen

    r_mid = np.sqrt(np.maximum(r_lo * r_hi, 1e-12))

    def _fn_x(x_in: FloatArray) -> FloatArray:
        return einasto_proj_point(np.asarray(x_in, dtype=np.float64) * float(r_s), float(r_s), float(r_t), float(alpha_e)) / norm3d

    lag_t, lag_w = _laguerre_gamma2_nodes(laguerre_order)
    sig_mis = np.zeros(n_b, dtype=np.float64)
    for t_val, wt in zip(lag_t, lag_w, strict=True):
        sig_mis += wt * miscentered_sigma(_fn_x, r_mid / float(r_s), (float(t_val) * float(sigma_mis)) / float(r_s), n_nodes=14)
    sig_mix = (1.0 - float(f_mis)) * sig_cen + float(f_mis) * sig_mis
    return sig_mix, sig_cen, sig_mis


def einasto_aperture_normalized_profile(
    r_lo: FloatArray,
    r_hi: FloatArray,
    R_lam_hiMpc: float,
    r_in_hiMpc: float,
    r_s: float,
    r_t: float,
    alpha_e: float,
    f_mis: float,
    sigma_mis: float,
    *,
    laguerre_order: int = 4,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Mis-centered truncated Einasto profile normalized to unit integral inside R <= R_lambda."""
    sig_bins, sig_cen_b, sig_mis_b = einasto_annular_profile(
        r_lo, r_hi, r_s, r_t, alpha_e, f_mis, sigma_mis, laguerre_order=laguerre_order
    )
    r_split = min(float(r_in_hiMpc), float(R_lam_hiMpc) * 0.95)
    r_in_e = np.linspace(1e-3, r_split, 5)
    r_out_e = np.linspace(r_split, float(R_lam_hiMpc), 7)
    r_all_e = np.concatenate([r_in_e[:-1], r_out_e])
    sig_all, _, _ = einasto_annular_profile(
        r_all_e[:-1], r_all_e[1:], r_s, r_t, alpha_e, f_mis, sigma_mis, laguerre_order=laguerre_order
    )
    mass_all = sig_all * math.pi * (r_all_e[1:] ** 2 - r_all_e[:-1] ** 2)
    int_in = float(np.sum(mass_all[:4]))
    int_ap = max(float(np.sum(mass_all)), 1e-12)
    return sig_bins / int_ap, sig_cen_b / int_ap, sig_mis_b / int_ap, int_in / int_ap


@timed
def build_slice_context(
    stack: FullSkyRichnessStack,
    z_bin: RedshiftBinSpec,
    cfg: AnalysisConfig,
    params: SelectionModelParams,
    *,
    cosmo_bundle: CosmologyBundle | None = None,
) -> dict[str, Any]:
    """Build strictly blind stacked observables and random-sky covariances for one redshift slice."""
    bundle = get_cosmology_bundle(cfg.cosmology) if cosmo_bundle is None else cosmo_bundle
    grid = cfg.profile_grid
    bounds = params.domain_bounds
    cov_p = params.covariance
    priors = params.calibration_priors

    x_edges = stack.R_over_Rlambda_edges
    n_rings = len(x_edges) - 1
    n_in = int(stack.n_aperture_annuli)
    ds_widths = stack.Delta_s_widths
    n_dsb = len(ds_widths)
    n_cell = n_rings * n_dsb
    n_s = int(stack.rnd_mean_s.shape[0])

    z = stack.z_lam
    lob = stack.lam_ob
    fg_ok = (
        np.all(stack.fg_ring > grid.cluster_fracgood_min, axis=1)
        & (stack.fg_cen > grid.cluster_fracgood_min)
        & np.all(stack.area_ring_eff > 1e-6, axis=1)
    )
    mz = fg_ok & (z >= z_bin.z_min) & (z < z_bin.z_max) & (lob >= bounds.lambda_cut_min) & (lob < bounds.lambda_ob_max)

    z_eff = float(np.mean(z[mz]))
    sc_z_all = stack.sc_bin[mz].astype(np.float64) * (26.4 / float(n_s))
    dz_ds = float(np.clip(np.polyfit(sc_z_all, z[mz].astype(np.float64), 1)[0], 0.015, 0.12))

    rnd_mean_s = stack.rnd_mean_s
    samp_z = stack.samp_z
    samp_sc = stack.samp_sc
    ms_z = (samp_z >= z_bin.z_min) & (samp_z < z_bin.z_max)
    if int(np.sum(ms_z)) >= 50:
        samp_sc_z = samp_sc[ms_z]
        mu_s_mat = rnd_mean_s[samp_sc_z]
        c_s_grad = np.cov(mu_s_mat, rowvar=False)
        c_s_grad = 0.5 * (c_s_grad + c_s_grad.T)

        slrm = stack.samp_lrm[ms_z]
        slrm_det = slrm.copy()
        for su in np.unique(samp_sc_z):
            msu = samp_sc_z == su
            if int(np.sum(msu)) >= 5:
                slrm_det[msu] -= float(np.mean(slrm[msu]))
        dv_zgrad = max(float(np.var(slrm, ddof=1) - np.var(slrm_det, ddof=1)), 0.0)
        mean_slrm = max(float(np.mean(slrm)), 0.5)
        lrm_cent = slrm - float(np.mean(slrm))
        c0_s_grad = np.mean((mu_s_mat - np.mean(mu_s_mat, axis=0)) * lrm_cent[:, None], axis=0)
    else:
        c_s_grad = np.zeros((n_cell, n_cell), dtype=np.float64)
        dv_zgrad = 0.0
        mean_slrm = 1.0
        c0_s_grad = np.zeros(n_cell, dtype=np.float64)

    dchi_dz = bundle.dchi_dz_hiMpc(z_eff)
    bh_spline_l1h, bh_20, beta_bh = halo_bias_spline_lambda_1h(bundle, z_eff)
    l_rs = dchi_dz * (5.50 * dz_ds)

    outer_ring_start = min(7, n_rings - 1)
    outer_idx = np.arange(outer_ring_start * n_dsb, n_rings * n_dsb)
    x_mid = np.sqrt(x_edges[:-1] * x_edges[1:])

    lam_edges = cfg.binning.lambda_ob_edges
    z_idx = z_bin.covariance_bin_idx
    bins: list[dict[str, Any]] = []

    for li in range(len(lam_edges) - 1):
        llo, lhi = float(lam_edges[li]), float(lam_edges[li + 1])
        mb = mz & (lob >= llo) & (lob < lhi)
        n_b = int(np.sum(mb))
        if n_b < cfg.binning.min_clusters_per_bin:
            continue

        li_r = li
        while li_r > 0 and int(stack.rnd_cnt_zl[z_idx, li_r]) < cfg.binning.min_random_sightlines:
            li_r -= 1

        rm_zl = stack.rnd_mean_zl[z_idx, li_r].reshape(n_rings, n_dsb)
        tot_r = np.sum(rm_zl * ds_widths[None, :], axis=1)
        g_ring = np.ones(n_rings, dtype=np.float64)
        g_ring[n_in:] = np.clip(tot_r[n_in:] / max(float(tot_r[n_rings - 1]), 1e-12), 0.90, 1.15)
        g_cell = np.repeat(g_ring, n_dsb)
        g_mat = np.outer(g_cell, g_cell)

        sc_b = stack.sc_bin[mb]
        n_tot_b = stack.n_tot_cell[mb] / g_cell[None, :]
        bg_cell_b = rnd_mean_s[sc_b] / g_cell[None, :]
        n_exc_raw = n_tot_b - bg_cell_b
        lob_b = lob[mb]
        z_b = z[mb]
        rlam_b = stack.R_lam_hiMpc[mb]
        lrm_b = stack.lam_rm_op[mb]
        area_b = stack.area_ring_eff[mb]
        area_med = np.median(area_b, axis=0)

        area_scale = area_b / np.maximum(area_med[None, :], 1e-6)
        area_scale_cell = np.repeat(area_scale, n_dsb, axis=1)
        n_exc = n_exc_raw * area_scale_cell
        n_bg_bar = (bg_cell_b * area_scale_cell).mean(axis=0)
        c_op = float(np.median(lrm_b / np.maximum(lob_b, 1.0)))

        c_rnd_tot = stack.rnd_cov_tot_zl[z_idx, li_r] / g_mat
        c_rnd_ab = stack.rnd_cov_ab_zl[z_idx, li_r] / g_mat
        c0_rnd_tot = (stack.rnd_c0_tot_zl[z_idx, li_r] / c_op) / g_cell
        c0_rnd_ab = (stack.rnd_c0_ab_zl[z_idx, li_r] / c_op) / g_cell
        lam_rnd = float(stack.rnd_lrm_mean_zl[z_idx, li_r]) / c_op
        var_rnd_tot = float(stack.rnd_lrm_var_zl[z_idx, li_r]) / (c_op ** 2)
        var_rnd_ab = float(stack.rnd_lrm_var_ab_zl[z_idx, li_r]) / (c_op ** 2)

        scale_r = lam_rnd / max(mean_slrm / c_op, 0.5)
        c_s_grad_g = c_s_grad / g_mat
        c0_s_grad_g = c0_s_grad / g_cell
        c_ab_det = 0.5 * ((c_rnd_ab - c_s_grad_g) + (c_rnd_ab - c_s_grad_g).T)
        ev_ab, vec_ab = np.linalg.eigh(c_ab_det)
        c_ab_det = (vec_ab * np.maximum(ev_ab, 0.0)) @ vec_ab.T
        c0_ab_det = c0_rnd_ab - (c0_s_grad_g / c_op) * scale_r
        var_ab_det = max(var_rnd_ab - (dv_zgrad / (c_op ** 2)) * (scale_r ** 2), 0.1 * var_rnd_ab)

        outer_mean = n_exc.mean(axis=0).reshape(n_rings, n_dsb)[outer_ring_start:, :].mean(axis=0)
        outer_pos = np.maximum(outer_mean, 1e-6)
        pi_base = outer_pos / np.sum(outer_pos * ds_widths)

        rlam_med = float(np.median(rlam_b))
        r_lo, r_hi, _ = effective_ring_bounds_hiMpc(rlam_med, x_edges, grid.R_min_hiMpc, grid.R_max_hiMpc)
        r_mid = np.sqrt(np.maximum(r_lo * r_hi, 1e-12))
        wp_mid = bundle.wp_lin_hiMpc(r_mid, z_eff)

        fg_ring_b = stack.fg_ring[mb]
        vol_nom = (area_b / np.maximum(fg_ring_b, 0.05))[:, :, None] * ds_widths[None, None, :]
        n_02_1_raw = (n_tot_b.reshape(-1, n_rings, n_dsb)[:, :n_in, :3] * vol_nom[:, :n_in, :3]).sum(axis=(1, 2))
        bg_ds_all = bg_cell_b.reshape(-1, n_rings, n_dsb).mean(axis=1)
        n_bg_ds = bg_ds_all.mean(axis=0)
        bg_ds = bg_ds_all[:, :3]
        r_in_b = np.maximum(grid.R_min_hiMpc, float(x_edges[0]) * rlam_b)
        rnd_in_b = (bg_ds * ds_widths[None, :3]).sum(axis=1) * (math.pi * r_in_b ** 2)
        rnd_ap_b = (bg_ds * ds_widths[None, :3]).sum(axis=1) * (math.pi * rlam_b ** 2)
        n_in02_exc = stack.n_ap_unw[mb] - n_02_1_raw - rnd_in_b
        n_in02_mean = float(n_in02_exc.mean())
        n_in02_var_mean = float(np.var(n_in02_exc) / n_b) + (0.015 * max(n_in02_mean, 1.0)) ** 2
        rnd_in_mean = float(rnd_in_b.mean())
        rnd_ap_med = float(np.median(rnd_ap_b))
        r_in_med = float(max(grid.R_min_hiMpc, float(x_edges[0]) * rlam_med))
        n_ap_exc_mean = float((stack.n_ap_unw[mb] - rnd_ap_b).mean())

        fl_b1 = cov_p.cov_rel_floor_low_lambda if llo < 10.0 else cov_p.cov_rel_floor_high_lambda
        n_bar = n_exc.mean(axis=0)
        c_emp = np.cov(n_exc, rowvar=False)
        c_emp = 0.5 * (c_emp + c_emp.T)
        c_stack = c_emp / n_b + np.diag((fl_b1 * np.maximum(np.abs(n_bar), 0.02)) ** 2)

        dlob_tmp = lob_b - lob_b.mean()
        n_out_res = n_exc[:, outer_idx] - np.outer(
            dlob_tmp,
            (dlob_tmp @ (n_exc[:, outer_idx] - n_bar[outer_idx])) / max(float(np.dot(dlob_tmp, dlob_tmp)), 1e-6),
        )
        tr_emp_out = float(np.sum(np.var(n_out_res, axis=0)))
        tr_rnd_out = float(np.sum(np.diag(c_rnd_tot)[outer_idx]))
        f_env = float(np.clip(cov_p.f_env_scale * tr_emp_out / max(tr_rnd_out, 1e-12), cov_p.f_env_min, cov_p.f_env_max))

        tr_shot_out = float(np.sum(np.maximum(np.diag(c_rnd_tot - c_rnd_ab)[outer_idx], 0.0)))
        tr_ab_det_out = max(float(np.sum(np.diag(c_ab_det)[outer_idx])), 1e-12)
        f_env_clust = float(
            np.clip(cov_p.f_env_scale * max(tr_emp_out - tr_shot_out, 0.0) / tr_ab_det_out, cov_p.f_env_min, cov_p.f_env_max)
        )

        # Fixed outer-ring index (ring n_rings - 1 = Ring 10 for 11-ring grid; fixes F3)
        outer_k = n_rings - 1
        r_out_tot = (n_tot_b[:, outer_k * n_dsb : (outer_k + 1) * n_dsb] * ds_widths[None, :]).sum(axis=1)
        r_out_bg = (bg_cell_b[:, outer_k * n_dsb : (outer_k + 1) * n_dsb] * ds_widths[None, :]).sum(axis=1)
        ratio_out = r_out_tot / np.maximum(r_out_bg, 1e-6)
        n_exp_out = r_out_bg * area_b[:, outer_k]
        var_shot_out = float(np.mean(1.0 / np.maximum(n_exp_out, 1.0)))
        sigma_b_cls = float(
            np.clip(
                math.sqrt(max(float(np.var(ratio_out)) - var_shot_out, 0.0)),
                priors.sigma_bkg_cluster_min,
                priors.sigma_bkg_cluster_max,
            )
        )

        bins.append(
            {
                "li": li,
                "llo": llo,
                "lhi": lhi,
                "N": n_b,
                "lob_mean": float(lob_b.mean()),
                "rlam_med": rlam_med,
                "r_lo": r_lo,
                "r_hi": r_hi,
                "r_mid": r_mid,
                "x_mid": x_mid,
                "wp_mid": wp_mid,
                "area_med": area_med,
                "c_op": c_op,
                "lam_rnd": lam_rnd,
                "var_rnd_tot": var_rnd_tot,
                "var_rnd_ab": var_rnd_ab,
                "var_rnd_ab_det": var_ab_det,
                "C_rnd_tot": c_rnd_tot,
                "C_rnd_ab": c_rnd_ab,
                "C_rnd_ab_det": c_ab_det,
                "c0_rnd_tot": c0_rnd_tot,
                "c0_rnd_ab": c0_rnd_ab,
                "c0_rnd_ab_det": c0_ab_det,
                "pi_base": pi_base,
                "n_bg_ds": n_bg_ds,
                "n_bg_bar": n_bg_bar,
                "g_cell": g_cell,
                "n_bar": n_bar,
                "n_in02_mean": n_in02_mean,
                "n_in02_var_mean": n_in02_var_mean,
                "rnd_in_mean": rnd_in_mean,
                "rnd_ap_med": rnd_ap_med,
                "r_in_med": r_in_med,
                "n_ap_exc_mean": n_ap_exc_mean,
                "C_emp": c_emp,
                "C_stack": c_stack,
                "f_env": f_env,
                "f_env_clust": f_env_clust,
                "sigma_b_cls": sigma_b_cls,
                "n_exc": n_exc,
                "lob": lob_b,
                "z": z_b,
                "rlam": rlam_b,
            }
        )

    w_rs = np.zeros((n_rings, n_cell), dtype=np.float64)
    for k in range(n_rings):
        for m_b in range(3):
            w_rs[k, k * n_dsb + m_b] = ds_widths[m_b]
    a2h_kk_list: list[float] = []
    for b in bins:
        if b["llo"] >= 14.0 and b["lhi"] <= 45.0:
            c_rs_ab = w_rs @ b["C_rnd_ab_det"] @ w_rs.T
            i_mat = annular_auto_integral(b["r_lo"], b["r_hi"], z_eff, bundle)
            sub_c, sub_i = c_rs_ab[n_in:, n_in:], i_mat[n_in:, n_in:]
            amp_kk = max(float(np.sum(sub_c * sub_i) / max(float(np.sum(sub_i ** 2)), 1e-30)), 1e-12)
            f_rs_base = max(float(np.sum(b["pi_base"][:3] * ds_widths[:3])), 0.2)
            a2h_kk_list.append(bh_20 * math.sqrt(amp_kk / max(l_rs / math.sqrt(2.0), 10.0)) / f_rs_base)
    a2h_kk_20 = float(np.median(a2h_kk_list)) if a2h_kk_list else 0.032

    return {
        "z_idx": z_idx,
        "z_label": z_bin.label,
        "zlo": z_bin.z_min,
        "zhi": z_bin.z_max,
        "lambda_ob_min": z_bin.lambda_ob_min,
        "z_eff": z_eff,
        "dz_ds": dz_ds,
        "A2h_kk_20": a2h_kk_20,
        "beta_bh": beta_bh,
        "bh_20": bh_20,
        "bh_spline_l1h": bh_spline_l1h,
        "L_rs": l_rs,
        "n_rings": n_rings,
        "n_aperture_annuli": n_in,
        "n_color_bands": n_dsb,
        "n_cells": n_cell,
        "Delta_s_widths": ds_widths,
        "bins": bins,
    }


@timed
def eval_radial_profile(
    b: dict[str, Any],
    lam_1h: float,
    prof_p: dict[str, float],
    bh_spline: CubicSpline,
    params: SelectionModelParams,
    *,
    n_rings: int = 11,
    n_aperture_annuli: int = 5,
    n_color_bands: int = 4,
    Delta_s_widths: FloatArray | None = None,
    use_rho_scaling: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
    """Evaluate 1-halo + 2-halo radial richness profile and Schur-conditioned covariance."""
    ds_widths = (
        np.array([2.20, 1.65, 1.65, 6.06], dtype=np.float64)
        if Delta_s_widths is None
        else np.asarray(Delta_s_widths, dtype=np.float64)
    )
    n_cell = n_rings * n_color_bands
    cov_p = params.covariance
    bounds = params.domain_bounds

    l1 = max(float(lam_1h), 1.0)
    bh_rel = max(float(bh_spline(math.log(l1))), 0.25)
    a2h = prof_p["A2h_20"] * bh_rel

    scale_m = (l1 / 20.0) ** prof_p["beta_r_s"]
    r_s = prof_p["r_s_lambda20_hiMpc"] * scale_m
    r_t = prof_p["r_t_lambda20_hiMpc"] * ((l1 / 20.0) ** (1.0 / 3.0))
    alpha_e = prof_p["alpha_einasto"]
    f_mis = prof_p["f_mis"]
    sigma_mis = prof_p["tau_mis"] * b["rlam_med"]

    probs_all, pi_1h_band = color_1h_bands_from_logits(
        prof_p["logit_f_blue_mid"],
        prof_p["logit_f_red_mid"],
        prof_p["logit_f_far_wing"],
        ds_widths,
    )
    f_rs_1h = float(np.sum(probs_all[:3]))
    sig_1h_r, sig_cen_r, sig_mis_r, frac_in_disc = einasto_aperture_normalized_profile(
        b["r_lo"],
        b["r_hi"],
        b["rlam_med"],
        b["r_in_med"],
        r_s,
        r_t,
        alpha_e,
        f_mis,
        sigma_mis,
        laguerre_order=params.quadrature.laguerre_order_miscentering,
    )

    sig_s = sigma_s_from_color_logits(
        prof_p["logit_f_blue_mid"],
        prof_p["logit_f_red_mid"],
        prof_p["logit_f_far_wing"],
        ds_widths,
    )
    pmem_ds, pmem_dw = pmem_color_quadrature(params.quadrature.gl_order_pmem)
    g_ds = np.exp(-0.5 * (pmem_ds / sig_s) ** 2) / (math.sqrt(2.0 * math.pi) * sig_s)
    g_ds_n = g_ds / max(float(np.sum(g_ds * pmem_dw)), 1e-6)
    n_bg_ds = b["n_bg_ds"]
    bg_mid = 0.5 * (n_bg_ds[1] + n_bg_ds[2])
    bg_grid = np.where(pmem_ds <= 1.10, n_bg_ds[0], bg_mid)

    sig_in_eff = 2.0 * frac_in_disc / max(math.pi * b["r_in_med"] ** 2, 1e-6)
    sig_in_all = np.concatenate([[sig_in_eff], sig_1h_r[:n_aperture_annuli]])
    mass_in_all = np.maximum(
        np.concatenate([[frac_in_disc], sig_1h_r[:n_aperture_annuli] * b["area_med"][:n_aperture_annuli]]), 0.0
    )
    u_2d = b["lob_mean"] * sig_in_all[:, None] * g_ds_n[None, :]
    p_2d = u_2d / np.maximum(u_2d + bg_grid[None, :], 1e-12)
    wt_2d = mass_in_all[:, None] * (g_ds_n * pmem_dw)[None, :]
    f_pmem_sat = float(np.sum(wt_2d * p_2d) / max(float(np.sum(wt_2d)), 1e-12))
    n_sat_ap = max(l1 - 1.0, 0.2) / max(f_pmem_sat, bounds.f_pmem_sat_min)
    sm = max(sigma_mis, 1e-3)

    def _gam2_cdf(rv: FloatArray | float) -> FloatArray | float:
        t = rv / sm
        return 1.0 - (1.0 + t) * np.exp(-t)

    bcg_in_disc = (1.0 - f_mis) + f_mis * float(_gam2_cdf(b["r_in_med"]))
    bcg_ring_prob = np.maximum(_gam2_cdf(b["r_hi"]) - _gam2_cdf(b["r_lo"]), 0.0)
    bcg_ring_sig = bcg_ring_prob / np.maximum(b["area_med"], 1e-6)
    pi_bcg = np.array([1.0 / float(ds_widths[0]), 0.0, 0.0, 0.0], dtype=np.float64)

    n_1h_cen = (n_sat_ap * sig_cen_r[:, None] * pi_1h_band[None, :]).reshape(n_cell)
    n_1h_mis = (
        n_sat_ap * sig_mis_r[:, None] * pi_1h_band[None, :] + bcg_ring_sig[:, None] * pi_bcg[None, :]
    ).reshape(n_cell)
    n_1h = (1.0 - f_mis) * n_1h_cen + f_mis * n_1h_mis

    w_perc = outer_percolation_window(b["x_mid"], b["lob_mean"], prof_p["p_perc"], params.percolation)
    sig_lss_r = float(a2h) * b["wp_mid"] * w_perc
    n_lss_base = (sig_lss_r[:, None] * b["pi_base"][None, :]).reshape(n_cell)
    n_lss_in = float(np.sum(n_lss_base.reshape(n_rings, n_color_bands)[0, :3] * ds_widths[:3])) * (
        math.pi * b["r_in_med"] ** 2
    )

    if float(lam_1h) < 1.0:
        base_tot = n_lss_base + max(float(lam_1h), 0.0) * n_1h
    else:
        base_tot = n_1h + n_lss_base
    in02_base = bcg_in_disc + n_sat_ap * frac_in_disc * f_rs_1h + n_lss_in

    cell_vol_2d = (b["area_med"][:, None] * ds_widths[None, :]).reshape(n_rings, n_color_bands)
    cell_vol = cell_vol_2d.reshape(n_cell)

    dn_mis = n_1h_mis - n_1h_cen
    cov_mis = (f_mis * (1.0 - f_mis) + cov_p.cov_miscentering_extra_frac * f_mis) * np.outer(dn_mis, dn_mis)
    cov_pois = np.diag(np.maximum(n_1h, 0.0) / np.maximum(cell_vol, 1e-6) + (prof_p["sigma_profile_shape"] * n_1h) ** 2)
    c1 = 0.5 * ((cov_pois + cov_mis) + (cov_pois + cov_mis).T)

    rho_scale = 1.0
    if use_rho_scaling:
        rho_2h = float(np.clip((b["lob_mean"] - l1) / max(b["lam_rnd"], 0.3), 0.4, 3.0))
        rho_scale = rho_2h ** cov_p.cov_offdiag_scale

    f_env = b["f_env_clust"]
    c_diff = np.maximum(b["C_rnd_tot"] - b["C_rnd_ab"], 0.0)
    c_diff = 0.5 * (c_diff + c_diff.T)
    c_2h = (
        c_diff
        + np.diag(np.maximum(n_lss_base, 0.0) / np.maximum(cell_vol, 1e-6))
        + (f_env * rho_scale) * b["C_rnd_ab_det"]
    )
    c_2h = 0.5 * (c_2h + c_2h.T)

    c0_diff = b["c0_rnd_tot"] - b["c0_rnd_ab"]
    c0 = c0_diff + (f_env * rho_scale) * b["c0_rnd_ab_det"]
    var_l2 = max(b["var_rnd_tot"] - b["var_rnd_ab"], 1e-6) + (f_env * rho_scale) * max(b["var_rnd_ab_det"], 0.0)
    var_l2 = max(var_l2, 0.25)

    ev, vec = np.linalg.eigh(c_2h)
    ev_min_raw = max(float(ev.min()), 1e-6 * max(float(ev.max()), 1.0))
    ev_clip = np.maximum(ev, 1e-6 * max(float(ev.max()), 1.0))
    c_2h_pd = (vec * ev_clip) @ vec.T

    quad = float(c0 @ ((vec * (1.0 / ev_clip)) @ (vec.T @ c0)))
    if quad > cov_p.schur_quad_max * var_l2:
        c0 = c0 * math.sqrt(cov_p.schur_quad_max * var_l2 / quad)

    c_2h_schur = c_2h_pd - cov_p.schur_damping * np.outer(c0, c0) / var_l2
    c_2h_schur = 0.5 * (c_2h_schur + c_2h_schur.T)
    ev_s, vec_s = np.linalg.eigh(c_2h_schur)
    ev_floor = max(cov_p.schur_eig_min * ev_min_raw, 1e-6 * max(float(ev_s.max()), 1.0))
    if float(ev_s.min()) < ev_floor:
        c_2h_schur = (vec_s * np.maximum(ev_s, ev_floor)) @ vec_s.T
        c_2h_schur = 0.5 * (c_2h_schur + c_2h_schur.T)

    c0_host = c0_diff + b["f_env"] * b["c0_rnd_ab"]
    var_l2_host = max(b["var_rnd_tot"] - b["var_rnd_ab"], 1e-6) + b["f_env"] * max(b["var_rnd_ab"], 0.0)
    sel_core_r = np.maximum((c0_host / max(var_l2_host, 0.25)).reshape(n_rings, n_color_bands)[:, 0], 0.0) * w_perc
    sel_sep = (sel_core_r[:, None] * b["pi_base"][None, :]).reshape(n_cell)
    raw_in_int = float(np.sum(sel_sep.reshape(n_rings, n_color_bands)[:n_aperture_annuli, :3] * cell_vol_2d[:n_aperture_annuli, :3]))
    f_disc_in = min((b["r_in_med"] / max(b["rlam_med"], 0.3)) ** 2, 0.5)
    sel_unit = sel_sep / max(raw_in_int, 1e-6)

    c_tot = 0.5 * ((c1 + c_2h_schur) + (c1 + c_2h_schur).T)
    return base_tot, c1, c_2h_schur, c_tot, sel_unit, in02_base, f_disc_in
