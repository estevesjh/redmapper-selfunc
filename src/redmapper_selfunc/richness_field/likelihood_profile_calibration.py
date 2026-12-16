"""Joint blind stacked-profile and cluster-counts calibration across redshift slices.

Strictly blind: reads only ``FullSkyRichnessStack`` optical observables and
writes ``RichnessProfileCalibration`` objects with zero simulation truth references.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import optimize
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve

from redmapper_selfunc.kernels.aperture_window import (
    bin_lob_quadrature,
    build_lam_rnd_spline,
    compute_blind_eta_R_spline,
    compute_pmem_invariant_kernels,
    gl_lambda_1h_nodes,
)
from redmapper_selfunc.kernels.limber_projection import build_blind_xi_predictor
from redmapper_selfunc.richness_field.radial_richness_profile import (
    build_slice_context,
    eval_radial_profile_batch,
)
from redmapper_selfunc.selection.sightline_kernel import (
    compute_frame_a_corr_1h_2h,
    compute_frame_a_mu2h_and_offset,
    eval_sightline_kernel_params,
    moments_2h_uncorrelated,
    p_lob_given_l1h_calibration,
    p_lob_given_l1h_percolated,
    schechter_phi_1h,
    schechter_phi_1h_tapered,
)
from redmapper_selfunc.survey.red_sequence import color_1h_bands_from_logits
from redmapper_selfunc.utils.data_products import FullSkyRichnessStack, RichnessProfileCalibration
from redmapper_selfunc.utils.io import read_fullsky_stack
from redmapper_selfunc.utils.model_parameters import SelectionModelParams
from redmapper_selfunc.utils.run_config import AnalysisConfig, RedshiftBinSpec
from redmapper_selfunc.utils.timing import (
    merge_timing_snapshot,
    reset_global_timings,
    snapshot_global_timings,
    timed,
)

FloatArray = NDArray[np.float64]


def _log_erfc_lower(val: float, mid: float, scale: float) -> float:
    z = (val - mid) / max(scale, 1e-6)
    if z > 6.0:
        return 0.0
    if z < -10.0:
        return -0.5 * z * z - math.log(-z * math.sqrt(2.0 * math.pi))
    return math.log(max(0.5 * math.erfc(-z / math.sqrt(2.0)), 1e-300))


def _compute_blind_ring_observables(
    stack: FullSkyRichnessStack,
    ctx: dict[str, Any],
    cfg: AnalysisConfig,
    params: SelectionModelParams,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
) -> dict[str, float]:
    """Measure blind outer-ring (rings 6 & 7) & random-sky quantile calibration observables."""
    w_gauss = np.array([2.0060, 0.7091, 0.7091, 0.2102], dtype=np.float64)
    n_rings = int(ctx["n_rings"])
    n_in = int(ctx["n_aperture_annuli"])
    n_dsb = int(ctx["n_color_bands"])
    bounds = params.domain_bounds

    b_20_list = [b for b in ctx["bins"] if abs(float(b["llo"]) - 20.0) < 1e-6]
    b_20 = b_20_list[0] if b_20_list else ctx["bins"][len(ctx["bins"]) // 2]
    m_rnd20 = float(b_20["lam_rnd"])
    s_rnd20 = math.sqrt(max(float(b_20["var_rnd_tot"]), 0.25))
    sig_rnd20 = math.sqrt(math.log(1.0 + (s_rnd20 / (m_rnd20 + 0.20)) ** 2))

    apply_fg_g = params.physics_assumptions.apply_mask_weights_in_annular_prior
    if apply_fg_g:
        fg_ok = (
            np.all(stack.fg_ring > cfg.profile_grid.cluster_fracgood_min, axis=1)
            & (stack.fg_cen > cfg.profile_grid.cluster_fracgood_min)
            & np.all(stack.area_ring_eff > 1e-6, axis=1)
        )
        mz = fg_ok & (stack.z_lam >= ctx["zlo"]) & (stack.z_lam < ctx["zhi"])
    else:
        mz = (stack.z_lam >= ctx["zlo"]) & (stack.z_lam < ctx["zhi"])

    lob_m: list[float] = []
    r6_raw: list[float] = []
    r7_raw: list[float] = []
    r6_cal_m: list[float] = []
    r6_cal_s: list[float] = []
    nap_m: list[float] = []
    w_ap: list[float] = []
    lob_all_m: list[float] = []

    for b in ctx["bins"]:
        lob_all_m.append(float(b["lob_mean"]))
        nap_m.append(float(b["n_ap_exc_mean"]))
        w_ap.append(float(b["N"]))
        if b["llo"] < 10.0:
            continue
        mb = mz & (stack.lam_ob >= b["llo"]) & (stack.lam_ob < b["lhi"])
        if apply_fg_g:
            n_cell_b = (stack.n_tot_cell[mb] / b["g_cell"][None, :]).reshape(-1, n_rings, n_dsb)
            rnd_b = (stack.rnd_mean_s[stack.sc_bin[mb]] / b["g_cell"][None, :]).reshape(-1, n_rings, n_dsb)
        else:
            n_cell_b = stack.n_tot_cell[mb].reshape(-1, n_rings, n_dsb)
            rnd_b = stack.rnd_mean_s[stack.sc_bin[mb]].reshape(-1, n_rings, n_dsb)
        ap_b = math.pi * (stack.R_lam_hiMpc[mb] ** 2)
        c6 = (n_cell_b[:, 6, :] * w_gauss[None, :]).sum(axis=1) * ap_b
        c7 = (n_cell_b[:, 7, :] * w_gauss[None, :]).sum(axis=1) * ap_b
        rnd6 = (rnd_b[:, 6, :] * w_gauss[None, :]).sum(axis=1) * ap_b
        f_scale = float(b["lam_rnd"] / max(float(np.mean(rnd6)), 1e-6))
        ring6_b = c6 * f_scale
        lob_m.append(float(b["lob_mean"]))
        r6_raw.append(float(np.mean(c6)))
        r7_raw.append(float(np.mean(c7)))
        r6_cal_m.append(float(np.mean(ring6_b)))
        r6_cal_s.append(float(np.std(ring6_b)))

    lob_m_a = np.array(lob_m, dtype=np.float64)
    sl_r6 = float(np.polyfit(np.log(lob_m_a / 20.0), np.log(r6_raw), 1)[0])
    sl_r7 = float(np.polyfit(np.log(lob_m_a / 20.0), np.log(r7_raw), 1)[0])
    m_ring_28 = float(np.exp(np.polyval(np.polyfit(np.log(lob_m_a / 28.0), np.log(r6_cal_m), 1), 0.0)))
    s20_ring = float(np.interp(24.0, lob_m_a, r6_cal_s))

    ms_z = (stack.samp_z >= ctx["zlo"]) & (stack.samp_z < ctx["zhi"])
    p10_rnd, p50_rnd, p90_rnd = float("nan"), float("nan"), float("nan")
    lam_bkg_local_pct = float(np.clip(0.20 * m_rnd20, bounds.lambda_rnd_local_min, bounds.lambda_rnd_local_max))
    beta_local_pct = max(lam_bkg_local_pct / max(m_rnd20, 0.10), bounds.beta_local_min)
    if int(np.sum(ms_z)) >= 50:
        sl_raw = stack.samp_lrm[ms_z] / max(float(b_20["c_op"]), 1e-6)
        scale_20 = m_rnd20 / max(float(np.mean(sl_raw)), 0.10)
        sl_20 = sl_raw * scale_20
        p10_rnd, p50_rnd, p90_rnd = [float(v) for v in np.percentile(sl_20, [10.0, 50.0, 90.0])]
        denom_pct = p10_rnd + p90_rnd - 2.0 * p50_rnd
        if denom_pct > 1e-6:
            a_pct_raw = (p50_rnd * p50_rnd - p10_rnd * p90_rnd) / denom_pct
            lam_bkg_local_pct = float(np.clip(a_pct_raw, bounds.lambda_rnd_local_min, bounds.lambda_rnd_local_max))
            beta_local_pct = float(
                np.clip(
                    lam_bkg_local_pct / max(m_rnd20, 0.10),
                    bounds.beta_local_min,
                    bounds.lambda_rnd_local_max / max(m_rnd20, 0.10),
                )
            )
            lam_bkg_local_pct = float(
                np.clip(beta_local_pct * m_rnd20, bounds.lambda_rnd_local_min, bounds.lambda_rnd_local_max)
            )

    wp20 = b_20["wp_mid"]
    ap_w = b_20["area_med"][:n_in]
    wp_in_ex = float((0.4 * wp20[0] * ap_w[0] + np.sum(wp20[1:n_in] * ap_w[1:n_in])) / np.sum(ap_w))
    g_in_ex = wp_in_ex / max(float(wp20[6]), 1e-6)
    if params.physics_assumptions.estimate_eta_R_from_randoms and lam_rnd_fn is not None:
        m_rnd_l1_20 = float(lam_rnd_fn(28.0))
    else:
        m_rnd_l1_20 = m_rnd20 * ((28.0 / b_20["lob_mean"]) ** 0.40)

    lob_a = np.array(lob_all_m, dtype=np.float64)
    nap_a = np.array(nap_m, dtype=np.float64)
    w_a = np.array(w_ap, dtype=np.float64)
    m_ap = (lob_a >= 12.0) & (lob_a <= 65.0)
    s_ap = float(np.polyfit(lob_a[m_ap], nap_a[m_ap], 1, w=np.sqrt(w_a[m_ap]))[0]) if int(np.sum(m_ap)) >= 3 else 0.95

    return {
        "m_rnd_l1_20": m_rnd_l1_20,
        "m_rnd20": m_rnd20,
        "sig_rnd20": sig_rnd20,
        "m_ring_28": m_ring_28,
        "s20_ring": s20_ring,
        "beta_ring": 0.5 * (sl_r6 + sl_r7),
        "G_in": g_in_ex,
        "s_ap": s_ap,
        "p10_rnd": p10_rnd,
        "p50_rnd": p50_rnd,
        "p90_rnd": p90_rnd,
        "lam_bkg_local_pct": lam_bkg_local_pct,
        "beta_local_pct": beta_local_pct,
    }


@timed
def fit_stacked_profile(
    stack: FullSkyRichnessStack,
    z_bin: RedshiftBinSpec,
    cfg: AnalysisConfig,
    params: SelectionModelParams,
) -> RichnessProfileCalibration:
    """Run strictly blind joint stacked-profile and counts calibration for one redshift slice."""
    t0 = time.perf_counter()
    phys = params.physics_assumptions
    rp = params.radial_richness_profile
    rf = params.richness_function
    sp_cfg = params.sightline_projection
    priors = params.calibration_priors
    bounds = params.domain_bounds
    opt_p = params.optimizer
    quad_p = params.quadrature

    ctx = build_slice_context(stack, z_bin, cfg, params)
    n_rings = int(ctx["n_rings"])
    n_in = int(ctx["n_aperture_annuli"])
    n_dsb = int(ctx["n_color_bands"])
    n_cell = int(ctx["n_cells"])
    ds_widths = ctx["Delta_s_widths"]
    rs_band_mask = np.tile(np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64), n_rings)

    lam_rnd_fn, dln_lrnd_fn = build_lam_rnd_spline(ctx["bins"])
    eta_R_fn, eta_R_tab = compute_blind_eta_R_spline(ctx, params, prof_p=None)
    prior_obs = _compute_blind_ring_observables(stack, ctx, cfg, params, lam_rnd_fn=lam_rnd_fn)
    xi_bundle = build_blind_xi_predictor(ctx, params, eta_R_fn=eta_R_fn)
    xi_sig_fn = xi_bundle["predict_sig"]

    cache_tag = (
        f"{cfg.run.tag}_{z_bin.label}_{int(phys.estimate_eta_R_from_randoms)}"
        f"{int(phys.use_pmem_invariant_response)}{int(phys.use_correlated_sightline_kernel)}"
        f"{int(phys.float_local_lambda_rnd)}{int(phys.use_two_way_corr_1h_2h)}"
    )

    bins_all = ctx["bins"]
    bins = [b for b in bins_all if b["llo"] >= z_bin.lambda_ob_min]
    lob_m_arr = np.array([b["lob_mean"] for b in bins], dtype=np.float64)
    nap_m_arr = np.array([b["n_ap_exc_mean"] for b in bins], dtype=np.float64)
    f_disc_med = float(np.median([min((b["r_in_med"] / max(b["rlam_med"], 0.3)) ** 2, 0.5) for b in bins]))
    alpha_2h_cur = [float(np.clip(prior_obs["s_ap"], 0.85, 1.50)) * (1.0 - f_disc_med)]

    n_obs = np.array([b["N"] for b in bins], dtype=np.float64)
    n_tot = float(np.sum(n_obs))
    m_rnd = float(prior_obs["m_rnd_l1_20"])
    m_rnd20 = float(prior_obs["m_rnd20"])

    n_bins = len(bins)
    n_lob_q = quad_p.gl_order_lambda_ob_bin
    n_l1_q = quad_p.gl_order_lambda_1h
    bq_sl = np.empty((n_bins, n_lob_q), dtype=np.float64)
    bq_sw = np.empty((n_bins, n_lob_q), dtype=np.float64)
    bq_l1 = np.empty((n_bins, n_lob_q, n_l1_q), dtype=np.float64)
    bq_dl1 = np.empty((n_bins, n_lob_q, n_l1_q), dtype=np.float64)
    for bi, b in enumerate(bins):
        sl_arr, sw_arr = bin_lob_quadrature(b["llo"], b["lhi"], order=n_lob_q)
        bq_sl[bi] = sl_arr
        bq_sw[bi] = sw_arr
        for qi, sl_v in enumerate(sl_arr):
            l1q, dl1q = gl_lambda_1h_nodes(float(sl_v), l1_lo=1.0, order=n_l1_q)
            bq_l1[bi, qi] = l1q
            bq_dl1[bi, qi] = dl1q
    bq_sl_3d = bq_sl[:, :, None]
    bq_sw_dl1 = bq_sw[:, :, None] * bq_dl1

    bm_l1 = np.empty((n_bins, n_l1_q), dtype=np.float64)
    bm_dl1 = np.empty((n_bins, n_l1_q), dtype=np.float64)
    for bi, b in enumerate(bins):
        l1m, dl1m = gl_lambda_1h_nodes(float(b["lob_mean"]), l1_lo=1.0, order=n_l1_q)
        bm_l1[bi] = l1m
        bm_dl1[bi] = dl1m
    bm_lob_2d = lob_m_arr[:, None]
    bin_m = [(bm_l1[bi], bm_dl1[bi]) for bi in range(n_bins)]
    bh_sp = ctx["bh_spline_l1h"]

    cf_stacks = [cho_factor(b["C_stack"], lower=True, check_finite=False) for b in bins]
    g_bg_list = [b["n_bg_bar"] for b in bins]
    g_cinv_g_list = [
        float(g @ cho_solve(cf_s, g, check_finite=False)) for g, cf_s in zip(g_bg_list, cf_stacks, strict=True)
    ]

    def _unpack_prof(th10: FloatArray) -> dict[str, float]:
        return {
            "r_s_lambda20_hiMpc": float(np.exp(th10[0])),
            "beta_r_s": float(th10[1]),
            "r_t_lambda20_hiMpc": float(np.exp(th10[2])),
            "alpha_einasto": float(th10[3]),
            "f_mis": float(th10[4]),
            "tau_mis": float(th10[5]),
            "logit_f_blue_mid": float(th10[6]),
            "logit_f_red_mid": float(th10[7]),
            "logit_f_far_wing": float(th10[8]),
            "A2h_20": float(ctx["A2h_kk_20"]),
            "beta_2h": float(ctx["beta_bh"]),
            "p_perc": float(th10[9]),
            "sigma_profile_shape": float(rp.sigma_profile_shape.init),
            "alpha_2h": float(alpha_2h_cur[0]),
        }

    def _unpack_sel(x7_in: FloatArray) -> dict[str, float]:
        if not phys.use_correlated_sightline_kernel:
            return {
                "mu_ln20": float(x7_in[2]),
                "beta_mu_2h": float(x7_in[3]),
                "sigma_ln_lambda_2h_lambda20": math.exp(float(x7_in[4])),
                "gamma_sigma_2h": float(x7_in[5]),
                "a20": math.exp(float(x7_in[6])),
            }
        return {
            "lambda_lss_lambda20": math.exp(float(x7_in[2])),
            "beta_mu_2h": float(x7_in[3]),
            "sigma_ln_lambda_2h_lambda20": math.exp(float(x7_in[4])),
            "gamma_sigma_2h": float(x7_in[5]),
            "beta_local_env": max(math.exp(float(x7_in[6])), bounds.beta_local_min),
        }

    def _profiled_counts(sch_p: dict[str, float], sel_p: dict[str, float]) -> tuple[float, dict[str, float], FloatArray]:
        phi_3d = schechter_phi_1h(bq_l1, sch_p)
        p_3d = p_lob_given_l1h_calibration(
            bq_sl_3d,
            bq_l1,
            sel_p,
            params,
            lam_rnd_fn=lam_rnd_fn,
            dln_lrnd_fn=dln_lrnd_fn,
            xi_bundle=xi_bundle,
            cache_tag=cache_tag,
        )
        i_b = np.maximum(np.sum(phi_3d * p_3d * bq_sw_dl1, axis=(1, 2)), 1e-30)
        phi = n_tot / float(np.sum(i_b))
        n_pred = i_b * phi
        ll_cnt = float(np.sum(n_obs * np.log(n_pred / n_obs) - (n_pred - n_obs)))
        sch_full = dict(sch_p)
        sch_full["log_phi"] = math.log(max(phi, 1e-12))
        return ll_cnt, sch_full, n_pred

    model_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    n_knots = quad_p.n_knots_lambda_1h_calibration

    def _build_models(th10: FloatArray) -> list[dict[str, Any]]:
        key = (tuple(np.round(th10, 5)), round(alpha_2h_cur[0], 5))
        if key in model_cache:
            return model_cache[key]
        prof_p = _unpack_prof(th10)
        ms: list[dict[str, Any]] = []
        for b in bins:
            lo_k = max(1.0, min(0.15 * float(b["lob_mean"]), 0.60 * float(b["llo"])))
            hi_k = max(float(b["lob_mean"]), 1.05 * float(b["llo"]))
            k_l1 = np.geomspace(lo_k, hi_k, n_knots)
            base_k, _, _, _, sel_u_k, in02_k, fd = eval_radial_profile_batch(
                b,
                k_l1,
                prof_p,
                bh_sp,
                params,
                n_rings=n_rings,
                n_aperture_annuli=n_in,
                n_color_bands=n_dsb,
                Delta_s_widths=ds_widths,
                use_rho_scaling=False,
                compute_cov=False,
            )
            k_aper, k_lss = compute_pmem_invariant_kernels(
                b, prof_p["p_perc"], params, n_rings=n_rings, n_color_bands=n_dsb
            )
            ms.append(
                {
                    "k_l1": k_l1,
                    "base_k": base_k,
                    "sel_u_k": sel_u_k,
                    "in02_k": in02_k,
                    "f_disc_in": fd,
                    "K_aper": k_aper,
                    "K_lss": k_lss,
                }
            )
        if len(model_cache) > 32:
            model_cache.clear()
        model_cache[key] = ms
        return ms

    def _eval_perp(
        ms: list[dict[str, Any]],
        sch_full: dict[str, float],
        sel_p: dict[str, float],
        alpha_2h: float,
        *,
        return_details: bool = False,
    ) -> Any:
        chi2 = 0.0
        b_bg_map: dict[str, dict[str, float]] = {}
        stack_profiles: dict[str, dict[str, Any]] = {}
        inv_sig2 = 1.0 / (priors.sigma_bkg_stack ** 2)

        wp_all = (
            schechter_phi_1h(bm_l1, sch_full)
            * p_lob_given_l1h_calibration(
                bm_lob_2d,
                bm_l1,
                sel_p,
                params,
                lam_rnd_fn=lam_rnd_fn,
                dln_lrnd_fn=dln_lrnd_fn,
                xi_bundle=xi_bundle,
                cache_tag=cache_tag,
            )
            * bm_dl1
        )
        wp_all /= np.maximum(np.sum(wp_all, axis=1, keepdims=True), 1e-300)

        k_l1_all = np.stack([bm["k_l1"] for bm in ms], axis=0)
        _, _, _, mu2h_all = eval_sightline_kernel_params(
            k_l1_all,
            sel_p,
            params,
            lam_rnd_fn=lam_rnd_fn,
            dln_lrnd_fn=dln_lrnd_fn,
            xi_bundle=xi_bundle,
            use_calibration_floor=True,
            return_det_mean=True,
            cache_tag=cache_tag,
        )

        for bi, (b, bm) in enumerate(zip(bins, ms, strict=True)):
            l1m = bm_l1[bi]
            wp = wp_all[bi]
            k_l1 = bm["k_l1"]
            mu2h_k = mu2h_all[bi]
            exc_k = b["lob_mean"] - k_l1 - mu2h_k
            in_r = bm["f_disc_in"] / max(1.0 - bm["f_disc_in"], 0.5)

            if not phys.use_pmem_invariant_response:
                mu_k = bm["base_k"] + (exc_k * float(alpha_2h))[:, None] * bm["sel_u_k"]
                in02_t = bm["in02_k"] + exc_k * float(alpha_2h) * in_r
            else:
                corr_12_k, d_lam_k, _, eta_k = compute_frame_a_corr_1h_2h(
                    k_l1, mu2h_k, xi_bundle, dln_lrnd_fn, params
                )
                dn_2h_eff = exc_k / np.maximum(d_lam_k * (1.0 - corr_12_k * corr_12_k), 1e-6)
                f_rnd_k = np.clip(lam_rnd_fn(k_l1 + mu2h_k) / np.maximum(mu2h_k, 0.10), 0.2, 1.0)
                amp_k = 1.0 + (1.0 / np.maximum(1.0 - eta_k, 1.0 - bounds.eta_R_max) - 1.0)[:, None] * rs_band_mask[None, :]
                k_2h_k = (bm["K_aper"][None, :] + f_rnd_k[:, None] * bm["K_lss"][None, :]) * amp_k
                mu_k = bm["base_k"] + dn_2h_eff[:, None] * k_2h_k
                ap_vol_rs = b["area_med"][:n_in, None] * ds_widths[None, :3]
                n_ap_k2h = np.sum(k_2h_k.reshape(-1, n_rings, n_dsb)[:, :n_in, :3] * ap_vol_rs[None, :, :], axis=(1, 2))
                in02_t = bm["in02_k"] + dn_2h_eff * n_ap_k2h * in_r

            l1_c = np.clip(l1m, k_l1[0], k_l1[-1])
            mu_pred = wp @ CubicSpline(k_l1, mu_k, axis=0)(l1_c)
            delta0 = b["n_bar"] - mu_pred
            in02_pred = float(wp @ CubicSpline(k_l1, in02_t)(l1_c))
            cf_s = cf_stacks[bi]

            if phys.float_local_lambda_rnd:
                g_bg = g_bg_list[bi]
                cinv_d0 = cho_solve(cf_s, delta0, check_finite=False)
                if phys.include_inner_core_in_background_fit:
                    num_db = float(g_bg @ cinv_d0) + b["rnd_in_mean"] * (b["n_in02_mean"] - in02_pred) / b["n_in02_var_mean"]
                    den_db = g_cinv_g_list[bi] + (b["rnd_in_mean"] ** 2) / b["n_in02_var_mean"] + inv_sig2
                else:
                    num_db = float(g_bg @ cinv_d0)
                    den_db = g_cinv_g_list[bi] + inv_sig2
                db_star = num_db / den_db
                delta_adj = delta0 - db_star * g_bg
                chi2 += float(delta_adj @ cho_solve(cf_s, delta_adj, check_finite=False)) + (db_star ** 2) * inv_sig2
                chi2 += ((b["n_in02_mean"] - db_star * b["rnd_in_mean"] - in02_pred) ** 2) / b["n_in02_var_mean"]
                b_bg_val = 1.0 + db_star
            else:
                chi2 += float(delta0 @ cho_solve(cf_s, delta0, check_finite=False))
                chi2 += ((b["n_in02_mean"] - in02_pred) ** 2) / b["n_in02_var_mean"]
                db_star = 0.0
                b_bg_val = 1.0

            if return_details:
                lbl = f"[{int(b['llo'])},{int(b['lhi'])})"
                b_bg_map[lbl] = {"b_bg": float(b_bg_val), "db": float(db_star)}
                bg_bar = np.maximum(b["n_bg_bar"], 1e-6)
                obs_ratio = ((b["n_bar"] + b["n_bg_bar"]) / bg_bar).reshape(n_rings, n_dsb)
                mod_ratio = ((mu_pred + b_bg_val * b["n_bg_bar"]) / bg_bar).reshape(n_rings, n_dsb)
                err_ratio = (np.sqrt(np.maximum(np.diag(b["C_stack"]), 0.0)) / bg_bar).reshape(n_rings, n_dsb)
                stack_profiles[lbl] = {
                    "N": int(b["N"]),
                    "lob_mean": float(b["lob_mean"]),
                    "b_bg": float(b_bg_val),
                    "x_mid": b["x_mid"].tolist(),
                    "r_mid": b["r_mid"].tolist(),
                    "obs_tot_over_bg": obs_ratio.tolist(),
                    "mod_tot_over_bg": mod_ratio.tolist(),
                    "err_tot_over_bg": err_ratio.tolist(),
                }
        if return_details:
            return chi2, b_bg_map, stack_profiles
        return chi2

    def _sightline_prior(sel_p: dict[str, float]) -> float:
        l1_test = np.array([20.0], dtype=np.float64)
        if not phys.use_correlated_sightline_kernel:
            mu_test, _ = moments_2h_uncorrelated(
                l1_test, sel_p, lambda_cut_min=bounds.lambda_cut_min, lambda_ob_max=bounds.lambda_ob_max
            )
            mu20 = float(mu_test[0])
            a20_val = float(sel_p["a20"])
        else:
            mu_test, a_test = compute_frame_a_mu2h_and_offset(l1_test, sel_p, lam_rnd_fn, params)
            mu20 = float(mu_test[0])
            a20_val = float(a_test[0])

        sig20_xi = float(xi_sig_fn(l1_test, mu_test, np.array([a20_val]))[0])
        f_cont_20 = mu20 / (20.0 + mu20)
        if not phys.use_correlated_sightline_kernel:
            beta_tot = float(sel_p["beta_mu_2h"])
        else:
            mu_lo_t, _ = compute_frame_a_mu2h_and_offset(np.array([19.0]), sel_p, lam_rnd_fn, params)
            mu_hi_t, _ = compute_frame_a_mu2h_and_offset(np.array([21.0]), sel_p, lam_rnd_fn, params)
            beta_tot = math.log(max(float(mu_hi_t[0]), 1e-6) / max(float(mu_lo_t[0]), 1e-6)) / math.log(21.0 / 19.0)
        dln_lob_dl1 = max((1.0 - f_cont_20) + f_cont_20 * beta_tot, 0.55)
        beta_expected = prior_obs["beta_ring"] / dln_lob_dl1

        lp = _log_erfc_lower(mu20, prior_obs["m_rnd_l1_20"], 0.15 * prior_obs["m_rnd_l1_20"])
        lp += _log_erfc_lower(1.22 * prior_obs["m_ring_28"], mu20, 0.12 * prior_obs["m_ring_28"])
        lp += -0.5 * ((mu20 - prior_obs["m_ring_28"]) / (priors.prior_sigma_mu_annular_rel * prior_obs["m_ring_28"])) ** 2
        lp += -0.5 * ((sel_p["sigma_ln_lambda_2h_lambda20"] - sig20_xi) / priors.prior_sigma_sigma_2h_xi) ** 2
        lp += _log_erfc_lower(sel_p["sigma_ln_lambda_2h_lambda20"], 0.65 * prior_obs["sig_rnd20"], 0.05)
        lp += -0.5 * ((beta_tot - beta_expected) / priors.prior_sigma_beta_tot) ** 2
        g_mu = sp_cfg.gamma_sigma_2h.prior_mean if sp_cfg.gamma_sigma_2h.prior_mean is not None else 0.03
        g_sig = sp_cfg.gamma_sigma_2h.prior_sigma if sp_cfg.gamma_sigma_2h.prior_sigma is not None else 0.06
        lp += -0.5 * ((sel_p["gamma_sigma_2h"] - g_mu) / g_sig) ** 2
        if not phys.use_correlated_sightline_kernel:
            lp += -0.5 * ((math.log(sel_p["a20"]) - math.log(1.0)) / 0.65) ** 2
        else:
            beta_loc_cen = max(float(prior_obs["beta_local_pct"]), bounds.beta_local_min)
            lp += -0.5 * ((math.log(sel_p["beta_local_env"]) - math.log(beta_loc_cen)) / priors.prior_sigma_ln_beta_local) ** 2
        return lp

    prof_fields = [
        rp.r_s_lambda20_hiMpc,
        rp.beta_r_s,
        rp.r_t_lambda20_hiMpc,
        rp.alpha_einasto,
        rp.f_mis,
        rp.tau_mis,
        rp.logit_f_blue_mid,
        rp.logit_f_red_mid,
        rp.logit_f_far_wing,
        rp.p_perc,
    ]
    th_p10 = np.array([p.to_opt() for p in prof_fields], dtype=np.float64)
    bnds_p10 = [p.opt_bounds() for p in prof_fields]

    if not phys.use_correlated_sightline_kernel:
        x7 = np.array(
            [rf.lambda_star.to_opt(), rf.alpha_schechter.to_opt(), 1.90, 0.55, math.log(0.60), 0.03, math.log(0.90)],
            dtype=np.float64,
        )
        bnds_x7 = [
            rf.lambda_star.opt_bounds(),
            rf.alpha_schechter.opt_bounds(),
            (0.80, 3.20),
            (0.30, 0.75),
            sp_cfg.sigma_ln_lambda_2h_lambda20.opt_bounds(),
            sp_cfg.gamma_sigma_2h.opt_bounds(),
            (math.log(0.25), math.log(3.50)),
        ]
    else:
        mu_lss_init = max(prior_obs["m_ring_28"] - prior_obs["m_rnd_l1_20"], 1.5)
        beta_lo = max(bounds.beta_local_min, bounds.lambda_rnd_local_min / max(m_rnd20, 0.5))
        beta_hi = max(beta_lo + 0.02, min(sp_cfg.beta_local_env.hi, bounds.lambda_rnd_local_max / max(m_rnd20, 0.5)))
        beta_loc_init = float(np.clip(float(prior_obs["beta_local_pct"]), beta_lo, beta_hi))
        x7 = np.array(
            [
                rf.lambda_star.to_opt(),
                rf.alpha_schechter.to_opt(),
                math.log(mu_lss_init),
                sp_cfg.beta_mu_2h.to_opt(),
                sp_cfg.sigma_ln_lambda_2h_lambda20.to_opt(),
                sp_cfg.gamma_sigma_2h.to_opt(),
                math.log(beta_loc_init),
            ],
            dtype=np.float64,
        )
        bnds_x7 = [
            rf.lambda_star.opt_bounds(),
            rf.alpha_schechter.opt_bounds(),
            sp_cfg.lambda_lss_lambda20.opt_bounds(),
            sp_cfg.beta_mu_2h.opt_bounds(),
            sp_cfg.sigma_ln_lambda_2h_lambda20.opt_bounds(),
            sp_cfg.gamma_sigma_2h.opt_bounds(),
            (math.log(beta_lo), math.log(beta_hi)),
        ]

    f_mis_mu = rp.f_mis.prior_mean if rp.f_mis.prior_mean is not None else 0.25
    f_mis_sig = rp.f_mis.prior_sigma if rp.f_mis.prior_sigma is not None else 0.08
    tau_mis_mu = rp.tau_mis.prior_mean if rp.tau_mis.prior_mean is not None else 0.18
    tau_mis_sig = rp.tau_mis.prior_sigma if rp.tau_mis.prior_sigma is not None else 0.06

    r2 = None
    for rnd in range(opt_p.n_outer_rounds):
        def _obj_profile(x12: FloatArray) -> float:
            tp = x12[:10]
            sch_p = {"log_phi": 0.0, "lambda_star": math.exp(float(x12[10])), "alpha_schechter": float(x12[11])}
            sel_p = _unpack_sel(x7)
            ll_cnt, sch_full, _ = _profiled_counts(sch_p, sel_p)
            chi2_p = float(_eval_perp(_build_models(tp), sch_full, sel_p, alpha_2h_cur[0]))
            prof_p = _unpack_prof(tp)
            pen = ((prof_p["f_mis"] - f_mis_mu) / f_mis_sig) ** 2 + ((prof_p["tau_mis"] - tau_mis_mu) / tau_mis_sig) ** 2
            return -(ll_cnt - 0.5 * priors.weight_orthogonal_stack_profile * chi2_p - 0.5 * pen)

        r1 = optimize.minimize(
            _obj_profile,
            np.concatenate([th_p10, x7[:2]]),
            method="L-BFGS-B",
            bounds=bnds_p10 + bnds_x7[:2],
            options={
                "maxiter": opt_p.profile_fit_maxiter_init if rnd == 0 else opt_p.profile_fit_maxiter_refine,
                "ftol": opt_p.profile_fit_ftol,
                "eps": opt_p.profile_fit_eps,
            },
        )
        th_p10 = r1.x[:10]
        x7[:2] = r1.x[10:12]

        prof_p = _unpack_prof(th_p10)
        if phys.estimate_eta_R_from_randoms:
            eta_R_fn, eta_R_tab = compute_blind_eta_R_spline(ctx, params, prof_p=prof_p)
            xi_bundle = build_blind_xi_predictor(ctx, params, eta_R_fn=eta_R_fn, prof_p=prof_p)
            xi_sig_fn = xi_bundle["predict_sig"]

        sch_t = {"log_phi": 0.0, "lambda_star": math.exp(float(x7[0])), "alpha_schechter": float(x7[1])}
        sel_t = _unpack_sel(x7)
        probs_all, _ = color_1h_bands_from_logits(
            prof_p["logit_f_blue_mid"], prof_p["logit_f_red_mid"], prof_p["logit_f_far_wing"], ds_widths
        )
        l1_means = np.array(
            [
                float(
                    np.sum(
                        (
                            schechter_phi_1h(l1m, sch_t)
                            * p_lob_given_l1h_calibration(
                                b["lob_mean"], l1m, sel_t, params,
                                lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle,
                            )
                            * dl1m
                            / max(
                                float(
                                    np.sum(
                                        schechter_phi_1h(l1m, sch_t)
                                        * p_lob_given_l1h_calibration(
                                            b["lob_mean"], l1m, sel_t, params,
                                            lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle,
                                        )
                                        * dl1m
                                    )
                                ),
                                1e-300,
                            )
                        )
                        * l1m
                    )
                )
                for b, (l1m, dl1m) in zip(bins, bin_m, strict=True)
            ],
            dtype=np.float64,
        )
        dl1_dlob = float(np.clip(np.polyfit(lob_m_arr, l1_means, 1)[0], 0.45, 0.84))
        s_b = float(np.polyfit(lob_m_arr, nap_m_arr, 1)[0])
        alpha_2h_cur[0] = (
            float(np.clip((s_b - float(np.sum(probs_all[:3])) * dl1_dlob) / max(1.0 - dl1_dlob, 0.16), 0.85, 1.75))
            * (1.0 - f_disc_med)
        )

        ms_fixed = _build_models(th_p10)

        def _obj_selection(x7_in: FloatArray) -> float:
            sch_p = {"log_phi": 0.0, "lambda_star": math.exp(float(x7_in[0])), "alpha_schechter": float(x7_in[1])}
            sel_p = _unpack_sel(x7_in)
            ll_cnt, sch_full, _ = _profiled_counts(sch_p, sel_p)
            chi2_p = float(_eval_perp(ms_fixed, sch_full, sel_p, alpha_2h_cur[0]))
            return -(ll_cnt - 0.5 * priors.weight_orthogonal_stack_cal * chi2_p + _sightline_prior(sel_p))

        r2 = optimize.minimize(
            _obj_selection,
            x7,
            method="L-BFGS-B",
            bounds=bnds_x7,
            options={
                "maxiter": opt_p.selection_fit_maxiter,
                "ftol": opt_p.selection_fit_ftol,
                "eps": opt_p.selection_fit_eps,
            },
        )
        x7 = r2.x

    prof_p = _unpack_prof(th_p10)
    if phys.estimate_eta_R_from_randoms:
        eta_R_fn, eta_R_tab = compute_blind_eta_R_spline(ctx, params, prof_p=prof_p)
        xi_bundle = build_blind_xi_predictor(ctx, params, eta_R_fn=eta_R_fn, prof_p=prof_p)
        xi_sig_fn = xi_bundle["predict_sig"]

    sch_p = {"log_phi": 0.0, "lambda_star": math.exp(float(x7[0])), "alpha_schechter": float(x7[1]), "lam0_low": 0.0}
    sel_p = _unpack_sel(x7)
    ll_cnt, sch_full, _ = _profiled_counts(sch_p, sel_p)
    chi2_perp, b_bg_bins, stack_profiles = _eval_perp(
        _build_models(th_p10), sch_full, sel_p, alpha_2h_cur[0], return_details=True
    )

    b0_low = bins_all[0]
    quad_cal = [
        (float(sl), float(sw), *gl_lambda_1h_nodes(float(sl), l1_lo=bounds.lambda_1h_min, order=quad_p.gl_order_lambda_1h))
        for b in bins
        for sl, sw in zip(*bin_lob_quadrature(b["llo"], b["lhi"], order=quad_p.gl_order_lambda_ob_bin), strict=True)
    ]
    quad_low0 = [
        (float(sl), float(sw), *gl_lambda_1h_nodes(float(sl), l1_lo=bounds.lambda_1h_min, order=quad_p.gl_order_lambda_1h))
        for sl, sw in zip(*bin_lob_quadrature(b0_low["llo"], b0_low["lhi"], order=quad_p.gl_order_lambda_ob_bin), strict=True)
    ]

    def _res_lam0(log_l0: float) -> float:
        sch_tmp = {**sch_p, "lam0_low": math.exp(float(log_l0))}
        i_hi = sum(
            sw
            * float(
                np.sum(
                    schechter_phi_1h_tapered(l1q, sch_tmp, lambda_1h_min=bounds.lambda_1h_min)
                    * p_lob_given_l1h_percolated(
                        sl, l1q, sel_p, m_rnd, params,
                        lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, cache_tag=cache_tag,
                    )
                    * dl1q
                )
            )
            for sl, sw, l1q, dl1q in quad_cal
        )
        i_0 = sum(
            sw
            * float(
                np.sum(
                    schechter_phi_1h_tapered(l1q, sch_tmp, lambda_1h_min=bounds.lambda_1h_min)
                    * p_lob_given_l1h_percolated(
                        sl, l1q, sel_p, m_rnd, params,
                        lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, cache_tag=cache_tag,
                    )
                    * dl1q
                )
            )
            for sl, sw, l1q, dl1q in quad_low0
        )
        return n_tot * i_0 / max(i_hi, 1e-30) - float(b0_low["N"])

    r_lo0, r_hi0 = _res_lam0(math.log(0.15)), _res_lam0(math.log(12.0))
    if r_lo0 * r_hi0 < 0.0:
        sch_full["lam0_low"] = float(math.exp(optimize.brentq(_res_lam0, math.log(0.15), math.log(12.0))))
    else:
        sch_full["lam0_low"] = 0.30 if abs(r_lo0) < abs(r_hi0) else 2.50

    mu_y2_20, sig_y2_20, a20_eff, mu20_v = eval_sightline_kernel_params(
        np.array([20.0]), sel_p, params,
        lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, use_calibration_floor=True,
    )
    sel_p["mu20_phys"] = float(mu20_v[0])
    if phys.use_correlated_sightline_kernel:
        sel_p["mu_ln20"] = float(mu_y2_20[0])
        sel_p["a20"] = float(a20_eff[0])
        sel_p["sig20_cond"] = float(sig_y2_20[0])

    l1_t = np.array([10.0, 20.0, 40.0], dtype=np.float64)
    _, _, a_t, m_t = eval_sightline_kernel_params(
        l1_t, sel_p, params,
        lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, use_calibration_floor=True,
    )
    s_xi = xi_sig_fn(l1_t, m_t, a_t)
    corr_20_a, dlam_20_a, _, eta_20_a = compute_frame_a_corr_1h_2h(
        np.array([20.0]), np.array([float(mu20_v[0])]), xi_bundle, dln_lrnd_fn, params
    )
    xi_summary = {
        "sig20_xi": float(s_xi[1]),
        "gamma_xi": float(-np.polyfit(np.log(l1_t / 20.0), np.log(s_xi), 1)[0]),
        "eta_R_20": float(eta_20_a[0]),
        "corr_1h_2h_20": float(corr_20_a[0]),
        "D_lam_20": float(dlam_20_a[0]),
    }

    dof_stack = max(len(bins) * (n_cell + 1) - 17, 1)
    return RichnessProfileCalibration(
        z_label=z_bin.label,
        z_cov_idx=z_bin.covariance_bin_idx,
        z_min=z_bin.z_min,
        z_max=z_bin.z_max,
        z_eff=float(ctx["z_eff"]),
        dz_ds=float(ctx["dz_ds"]),
        A2h_kk_20=float(ctx["A2h_kk_20"]),
        beta_bh=float(ctx["beta_bh"]),
        profile_params=prof_p,
        schechter_params=sch_full,
        sightline_params=sel_p,
        xi_summary=xi_summary,
        eta_R_bins=eta_R_tab if phys.estimate_eta_R_from_randoms else [],
        b_bg_stack=b_bg_bins,
        stack_profiles=stack_profiles,
        blind_prior_obs=prior_obs,
        logL_counts=float(ll_cnt),
        chi2_perp=float(chi2_perp),
        chi2_red_stack=float(chi2_perp / dof_stack),
        opt_success=bool(r2.success) if r2 is not None else False,
        opt_nit=int(r2.nit) if r2 is not None else 0,
        cal_runtime_s=float(time.perf_counter() - t0),
        worker_timings={},
    )


def _calibrate_slice_worker(
    args: tuple[str, str | None, str | None, RedshiftBinSpec, AnalysisConfig, SelectionModelParams],
) -> RichnessProfileCalibration:
    stack_path, cc_path, cm_path, z_bin, cfg, params = args
    reset_global_timings(enabled=cfg.run.profile_timings)
    stack = read_fullsky_stack(stack_path, color_coord_path=cc_path, color_midpoints_path=cm_path)
    cal = fit_stacked_profile(stack, z_bin, cfg, params)
    cal.worker_timings = snapshot_global_timings()
    return cal


@timed
def calibrate_all_slices(
    cfg: AnalysisConfig,
    params: SelectionModelParams,
    *,
    stack: FullSkyRichnessStack | None = None,
) -> list[RichnessProfileCalibration]:
    """Calibrate all science redshift slices in parallel (or sequentially if ``max_workers == 1``)."""
    z_bins = cfg.binning.z_bins
    n_wrk = min(cfg.run.max_workers, len(z_bins))
    if n_wrk <= 1 or stack is not None:
        st = stack or read_fullsky_stack(
            cfg.paths.fullsky_stack_path,
            color_coord_path=cfg.paths.color_coord_path,
            color_midpoints_path=cfg.paths.color_midpoints_path,
        )
        return [fit_stacked_profile(st, zb, cfg, params) for zb in z_bins]

    tasks = [
        (cfg.paths.fullsky_stack_path, cfg.paths.color_coord_path, cfg.paths.color_midpoints_path, zb, cfg, params)
        for zb in z_bins
    ]
    with ProcessPoolExecutor(max_workers=n_wrk) as ex:
        results = list(ex.map(_calibrate_slice_worker, tasks))
    for cal in results:
        merge_timing_snapshot(cal.worker_timings)
    return results
