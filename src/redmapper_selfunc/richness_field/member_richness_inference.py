"""Per-cluster member-richness lambda_1h posterior deconvolution and forward bridge.

Strictly blind: reads only ``FullSkyRichnessStack`` and ``RichnessProfileCalibration``
and produces ``MemberRichnessInference`` with zero simulation truth references.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import smatch
from numpy.typing import NDArray
from scipy import optimize, stats
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d
from scipy.linalg import cho_factor, cho_solve

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.kernels.aperture_window import (
    bin_lob_quadrature,
    build_lam_rnd_spline,
    compute_blind_eta_R_spline,
    compute_pmem_invariant_kernels,
    gl_lambda_1h_nodes,
    gl_unit_nodes,
)
from redmapper_selfunc.kernels.limber_projection import build_blind_xi_predictor
from redmapper_selfunc.richness_field.radial_richness_profile import (
    build_slice_context,
    einasto_3d_norm,
    einasto_proj_point,
    eval_radial_profile_batch,
)
from redmapper_selfunc.selection.percolation import percolation_survival
from redmapper_selfunc.selection.sightline_kernel import (
    compute_frame_a_corr_1h_2h,
    eval_sightline_kernel_params,
    moments_2h_uncorrelated,
    p_lob_given_l1h_percolated,
    schechter_phi_1h_tapered,
    shifted_lognormal_fcont_pdf,
)
from redmapper_selfunc.survey.red_sequence import gaussian_band_densities
from redmapper_selfunc.utils.data_products import (
    FullSkyRichnessStack,
    MemberRichnessInference,
    RichnessProfileCalibration,
)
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
IntArray = NDArray[np.int64]


def _vectorized_inv_cdf(u: FloatArray | float, cdf: FloatArray, x: FloatArray) -> FloatArray:
    """Vectorized row-wise inverse CDF matching ``[np.interp(u[i], cdf[i], x[i])]``."""
    n_rows = cdf.shape[0]
    u_arr = np.broadcast_to(np.asarray(u, dtype=np.float64), (n_rows,))
    hi = np.argmax(cdf > u_arr[:, None], axis=1)
    hi_safe = np.maximum(hi, 1)
    lo = hi_safe - 1
    rows = np.arange(n_rows)
    c_lo = cdf[rows, lo]
    c_hi = cdf[rows, hi_safe]
    x_lo = x[rows, lo]
    x_hi = x[rows, hi_safe]
    dc = c_hi - c_lo
    frac = np.where(dc > 0.0, (u_arr - c_lo) / np.where(dc > 0.0, dc, 1.0), 0.0)
    out = x_lo + frac * (x_hi - x_lo)
    return np.where(u_arr < cdf[:, 0], x[:, 0], np.where(u_arr >= cdf[:, -1], x[:, -1], out))


def _fit_shifted_lognormal_offset_1d(x: FloatArray, a_min: float = 0.08) -> float:
    """Blind 1D offset a_k minimizing residual skewness of ln(ratio + a_k), guarded against flat cells."""
    s0 = float(np.std(x))
    if not math.isfinite(s0) or s0 < 1e-9:
        return float(a_min)
    xmin = float(np.min(x))
    lo = max(a_min, -xmin + 0.02 * s0)
    hi = lo + 25.0 * s0

    def obj(la: float) -> float:
        y = np.log(np.maximum(x + math.exp(la), 1e-12))
        if float(np.std(y)) < 1e-12:
            return 0.0
        val = float(stats.skew(y))
        return abs(val) if math.isfinite(val) else 1e6

    grid = np.linspace(math.log(lo), math.log(hi), 24)
    vals = [obj(float(g)) for g in grid]
    i0 = int(np.argmin(vals))
    a_lo = float(grid[max(0, i0 - 1)])
    a_hi = float(grid[min(len(grid) - 1, i0 + 1)])
    if a_hi <= a_lo + 1e-9:
        return float(math.exp(a_lo))
    opt = optimize.minimize_scalar(obj, bounds=(a_lo, a_hi), method="bounded")
    return float(math.exp(opt.x))


def _lagrange_3pt_peak(l1_grid: FloatArray, c2_grid: FloatArray) -> tuple[FloatArray, float, float]:
    """Non-uniform 3-point Lagrange parabolic mode of the per-cluster profile chi-squared."""
    n_cls, n_g = c2_grid.shape
    idx_min = np.argmin(c2_grid, axis=1)
    at_bnd = (idx_min == 0) | (idx_min == (n_g - 1))
    l1_star = l1_grid[np.arange(n_cls), idx_min].copy()

    interior = np.where(~at_bnd)[0]
    if len(interior) > 0:
        k = idx_min[interior]
        x0 = l1_grid[interior, k]
        xm = l1_grid[interior, k - 1]
        xp = l1_grid[interior, k + 1]
        c0 = c2_grid[interior, k]
        cm = c2_grid[interior, k - 1]
        cp = c2_grid[interior, k + 1]
        hm = x0 - xm
        hp = xp - x0
        dc_m = cm - c0
        dc_p = cp - c0
        denom = hp * dc_m + hm * dc_p
        good = denom > 1e-12
        dx = np.where(good, 0.5 * (hp * hp * dc_m - hm * hm * dc_p) / np.where(good, denom, 1.0), 0.0)
        l1_star[interior] = np.clip(x0 + dx, xm, xp)

    c2_min = c2_grid[np.arange(n_cls), idx_min][:, None]
    is_loc_min = (
        (c2_grid[:, 1:-1] < c2_grid[:, :-2])
        & (c2_grid[:, 1:-1] < c2_grid[:, 2:])
        & (c2_grid[:, 1:-1] - c2_min < 4.0)
    )
    n_loc_min = np.sum(is_loc_min, axis=1)
    return l1_star, float(np.mean(at_bnd)), float(np.mean(n_loc_min >= 2))


@timed
def _build_slice_neighbor_templates(
    stack: FullSkyRichnessStack,
    idx_z: IntArray,
    prof_p: dict[str, float],
    s_cont: FloatArray,
    cfg: AnalysisConfig,
    params: SelectionModelParams,
) -> dict[str, Any]:
    """Multi-halo neighbor superposition templates ``(T_poor, T_rich, f_rich_core)`` via ``smatch``."""
    mi = params.member_richness_inference
    ra, dec, z = stack.ra_deg, stack.dec_deg, stack.z_lam
    lob = stack.lam_ob
    rlam = stack.R_lam_hiMpc
    x_edges = stack.R_over_Rlambda_edges
    ds_widths = stack.Delta_s_widths
    n_cell = (len(x_edges) - 1) * len(ds_widths)

    bundle = get_cosmology_bundle(cfg.cosmology)
    chi = bundle.chi_hiMpc(z)
    theta_lam_rad = rlam / np.maximum(chi, 1.0)
    theta_lam_deg = np.degrees(theta_lam_rad)

    n_z = len(idx_z)
    loc_of_cat = np.full(len(z), -1, dtype=np.int32)
    loc_of_cat[idx_z] = np.arange(n_z, dtype=np.int32)

    rmax_deg = float(np.max(theta_lam_deg[idx_z])) * (mi.neighbor_x_max + 0.05)
    ns = 64 if rmax_deg > 1.4 else (128 if rmax_deg > 0.6 else 256)
    s_lo = float(s_cont[idx_z].min()) - (mi.neighbor_Delta_s_max + 0.22)
    s_hi = float(s_cont[idx_z].max()) + (mi.neighbor_Delta_s_max + 0.22)
    m_cand = np.where((s_cont >= s_lo) & (s_cont <= s_hi))[0]
    pairs = smatch.match(ra[idx_z], dec[idx_z], rmax_deg, ra[m_cand], dec[m_cand], nside=ns, maxmatch=0)

    i1 = idx_z[pairs["i1"]]
    i2 = m_cand[pairs["i2"]]
    keep = i1 != i2
    i1, i2 = i1[keep], i2[keep]
    theta_ij = np.arccos(np.clip(pairs["cosdist"][keep], -1.0, 1.0))
    x_ij = theta_ij / theta_lam_rad[i1]
    ds_ij = s_cont[i2] - s_cont[i1]
    okp = (x_ij <= mi.neighbor_x_max) & (np.abs(ds_ij) <= mi.neighbor_Delta_s_max)
    i1, i2, x_ij, ds_ij = i1[okp], i2[okp], x_ij[okp], ds_ij[okp]

    loc1 = loc_of_cat[i1]
    rlam_i = rlam[i1]
    lob_j = lob[i2]
    lob_i = lob[i1]

    x_mid = np.sqrt(x_edges[:-1] * x_edges[1:])
    r_mid_i = x_mid[None, :] * rlam_i[:, None]
    r0_ij = x_ij * rlam_i
    l1_j_app = np.maximum(mi.neighbor_lambda_1h_frac * lob_j, mi.neighbor_lambda_1h_min)
    rs_j = prof_p["r_s_lambda20_hiMpc"] * ((l1_j_app / 20.0) ** prof_p["beta_r_s"])
    ae = prof_p["alpha_einasto"]

    u_rgrid = np.geomspace(0.02, 15.0, 200, dtype=np.float64)
    prof_1d = einasto_proj_point(u_rgrid, 1.0, 6.5, ae) / einasto_3d_norm(1.0, 6.5, ae)
    spl_p1d = interp1d(u_rgrid, prof_1d, bounds_error=False, fill_value=(float(prof_1d[0]), 0.0))

    n_phi = params.quadrature.azimuthal_phi_order
    phi_g = np.linspace(0.0, math.pi, n_phi)
    phi_w = np.ones(n_phi, dtype=np.float64) / float(n_phi - 1)
    phi_w[0] *= 0.5
    phi_w[-1] *= 0.5

    t_poor = np.zeros((n_z, n_cell), dtype=np.float64)
    t_rich = np.zeros((n_z, n_cell), dtype=np.float64)
    mr = lob_j > lob_i

    n_pairs = len(i1)
    chunk = 250_000
    for s0 in range(0, n_pairs, chunk):
        s1 = min(s0 + chunk, n_pairs)
        rm_c = r_mid_i[s0:s1]
        r0_c = r0_ij[s0:s1]
        rs_c = rs_j[s0:s1]
        r2_sep = np.sqrt(
            np.maximum(
                rm_c[:, :, None] ** 2
                + r0_c[:, None, None] ** 2
                - 2.0 * rm_c[:, :, None] * r0_c[:, None, None] * np.cos(phi_g[None, None, :]),
                1e-4,
            )
        )
        sig_pair_r = np.sum(spl_p1d(r2_sep / rs_c[:, None, None]) * phi_w[None, None, :], axis=2) / (rs_c[:, None] ** 2)
        p_band = gaussian_band_densities(ds_ij[s0:s1], mi.neighbor_sigma_s, ds_widths)
        t_pair = (lob_j[s0:s1, None, None] * sig_pair_r[:, :, None] * p_band[:, None, :]).reshape(-1, n_cell)
        loc_c = loc1[s0:s1]
        mr_c = mr[s0:s1]
        if np.any(mr_c):
            np.add.at(t_rich, loc_c[mr_c], t_pair[mr_c])
        if np.any(~mr_c):
            np.add.at(t_poor, loc_c[~mr_c], t_pair[~mr_c])

    col_wt = np.exp(-0.5 * (ds_ij / mi.neighbor_color_weight) ** 2)
    rj_over_ri = (lob_j / np.maximum(lob_i, 1.0)) ** 0.2
    in_rich_shadow = mr & (x_ij <= mi.neighbor_shadow_scale * rj_over_ri)
    f_shadow_val = np.where(
        in_rich_shadow,
        ((lob_j / np.maximum(lob_i, 1.0)) ** 0.5) * np.exp(-0.5 * (x_ij / rj_over_ri) ** 2) * col_wt,
        0.0,
    )

    f_rich_core = np.zeros(n_z, dtype=np.float64)
    n_nbr_x2 = np.zeros(n_z, dtype=np.int64)
    np.add.at(f_rich_core, loc1[in_rich_shadow], f_shadow_val[in_rich_shadow])
    np.add.at(n_nbr_x2, loc1[(x_ij <= 2.0) & (np.abs(ds_ij) <= 2.75)], 1)

    return {
        "T_poor": t_poor,
        "T_rich": t_rich,
        "f_rich_core": f_rich_core,
        "n_nbr_x2": n_nbr_x2,
    }


@timed
def fit_forward_bridge(
    bin_records: list[dict[str, Any]],
    sch_init: dict[str, float],
    m_rnd: float,
    fg: FloatArray,
    w_fg: FloatArray,
    params: SelectionModelParams,
    *,
    min_llo: float = 10.0,
    lam_rnd_fn: Any = None,
    dln_lrnd_fn: Any = None,
    xi_bundle: dict[str, Any] | None = None,
    cache_tag: str = "",
) -> dict[str, float]:
    """Fit compact power-law selection-kernel parameters to the deconvolved per-bin PDFs."""
    mi = params.member_richness_inference
    bounds = params.domain_bounds
    quad_p = params.quadrature
    use_corr = params.physics_assumptions.use_correlated_kernel_in_bridge and (lam_rnd_fn is not None)

    use_bins = [b for b in bin_records if b["llo"] >= min_llo]
    n_obs_all = np.array([b["N"] for b in bin_records], dtype=np.float64)
    n_tot = float(n_obs_all.sum())

    n_all_bins = len(bin_records)
    n_lob_q = quad_p.gl_order_lambda_ob_bin
    n_l1_q = quad_p.gl_order_lambda_1h
    bq_sl = np.empty((n_all_bins, n_lob_q), dtype=np.float64)
    bq_sw = np.empty((n_all_bins, n_lob_q), dtype=np.float64)
    bq_l1 = np.empty((n_all_bins, n_lob_q, n_l1_q), dtype=np.float64)
    bq_dl1 = np.empty((n_all_bins, n_lob_q, n_l1_q), dtype=np.float64)
    for bi, b in enumerate(bin_records):
        sl_arr, sw_arr = bin_lob_quadrature(b["llo"], b["lhi"], order=n_lob_q)
        bq_sl[bi] = sl_arr
        bq_sw[bi] = sw_arr
        for qi, sl_v in enumerate(sl_arr):
            l1q, dl1q = gl_lambda_1h_nodes(float(sl_v), l1_lo=bounds.lambda_1h_min, order=n_l1_q)
            bq_l1[bi, qi] = l1q
            bq_dl1[bi, qi] = dl1q
    bq_sl_3d = bq_sl[:, :, None]
    bq_sw_dl1 = bq_sw[:, :, None] * bq_dl1

    p_tgt = [np.maximum(np.asarray(b["pdf_2comp"], dtype=np.float64), 1e-12) for b in use_bins]
    p_tgt = [pt / float(np.sum(pt * w_fg)) for pt in p_tgt]
    p_tgt_arr = np.stack(p_tgt, axis=0) if p_tgt else np.empty((0, len(fg)), dtype=np.float64)
    use_lob_2d = np.array([b["lob_mean"] for b in use_bins], dtype=np.float64)[:, None]
    use_l1g = use_lob_2d * fg[None, :]
    use_valid = use_l1g >= bounds.lambda_1h_min
    w_bins = np.sqrt(np.array([b["N"] for b in use_bins], dtype=np.float64))
    w_bins /= float(np.mean(w_bins))
    lam0_init = float(sch_init.get("lam0_low", 0.0))

    if not use_corr:
        def obj_uncorr(th: FloatArray) -> float:
            sel_p = {
                "mu_ln20": float(th[0]),
                "beta_mu_2h": float(th[1]),
                "sigma_ln_lambda_2h_lambda20": math.exp(float(th[2])),
                "gamma_sigma_2h": float(th[3]),
                "a20": math.exp(float(th[4])),
            }
            sch_p = {
                "log_phi": 0.0,
                "lambda_star": math.exp(float(th[5])),
                "alpha_schechter": float(th[6]),
                "lam0_low": lam0_init,
            }
            pm_all = np.where(
                use_valid,
                schechter_phi_1h_tapered(use_l1g, sch_p, lambda_1h_min=bounds.lambda_1h_min)
                * p_lob_given_l1h_percolated(
                    use_lob_2d, use_l1g, sel_p, m_rnd, params, force_uncorrelated=True
                ),
                0.0,
            )
            pm_all /= np.maximum(np.sum(pm_all * w_fg[None, :], axis=1, keepdims=True), 1e-300)
            kl_all = np.sum(
                w_fg[None, :]
                * np.where(p_tgt_arr > 1e-12, p_tgt_arr * np.log(p_tgt_arr / np.maximum(pm_all, 1e-12)), 0.0),
                axis=1,
            )
            loss = float(mi.bridge_kl_weight * np.sum(w_bins * kl_all))

            phi_3d = schechter_phi_1h_tapered(bq_l1, sch_p, lambda_1h_min=bounds.lambda_1h_min)
            p_3d = p_lob_given_l1h_percolated(
                bq_sl_3d, bq_l1, sel_p, m_rnd, params, force_uncorrelated=True
            )
            i_b = np.maximum(np.sum(phi_3d * p_3d * bq_sw_dl1, axis=(1, 2)), 1e-30)
            phi = n_tot / float(np.sum(i_b))
            n_pred = i_b * phi
            ll_cnt = float(np.sum(n_obs_all * np.log(n_pred / n_obs_all) - (n_pred - n_obs_all)))
            p_sch = (
                0.5 * ((math.exp(float(th[5])) - sch_init["lambda_star"]) / 8.0) ** 2
                + 0.5 * ((float(th[6]) - sch_init["alpha_schechter"]) / 0.15) ** 2
            )
            return loss - mi.bridge_counts_weight * ll_cnt + p_sch

        x0 = [
            1.85,
            0.56,
            math.log(0.60),
            0.02,
            math.log(0.85),
            math.log(max(sch_init["lambda_star"], 15.0)),
            sch_init["alpha_schechter"],
        ]
        bnds = [
            (0.5, 3.0),
            (0.20, 1.10),
            (math.log(0.20), math.log(1.20)),
            (-0.30, 0.30),
            (math.log(0.15), math.log(3.5)),
            (math.log(12.0), math.log(120.0)),
            (-3.2, -1.0),
        ]
        res = optimize.minimize(obj_uncorr, x0, method="L-BFGS-B", bounds=bnds)
        sel_rec = {
            "mu_ln20": float(res.x[0]),
            "beta_mu_2h": float(res.x[1]),
            "sigma_ln_lambda_2h_lambda20": math.exp(float(res.x[2])),
            "gamma_sigma_2h": float(res.x[3]),
            "a20": math.exp(float(res.x[4])),
        }
        m20, _ = moments_2h_uncorrelated(
            np.array([20.0]), sel_rec, lambda_cut_min=bounds.lambda_cut_min, lambda_ob_max=bounds.lambda_ob_max
        )
        sel_rec["mu20_phys"] = float(m20[0])
        return sel_rec

    # Correlated forward bridge using the same Frame A kernel as calibration
    def obj_corr(th: FloatArray) -> float:
        sel_p = {
            "lambda_lss_lambda20": math.exp(float(th[0])),
            "beta_mu_2h": float(th[1]),
            "sigma_ln_lambda_2h_lambda20": math.exp(float(th[2])),
            "gamma_sigma_2h": float(th[3]),
            "beta_local_env": max(math.exp(float(th[4])), bounds.beta_local_min),
        }
        sch_p = {
            "log_phi": 0.0,
            "lambda_star": math.exp(float(th[5])),
            "alpha_schechter": float(th[6]),
            "lam0_low": lam0_init,
        }
        pm_all = np.where(
            use_valid,
            schechter_phi_1h_tapered(use_l1g, sch_p, lambda_1h_min=bounds.lambda_1h_min)
            * p_lob_given_l1h_percolated(
                use_lob_2d,
                use_l1g,
                sel_p,
                m_rnd,
                params,
                lam_rnd_fn=lam_rnd_fn,
                dln_lrnd_fn=dln_lrnd_fn,
                xi_bundle=xi_bundle,
                cache_tag=cache_tag,
            ),
            0.0,
        )
        pm_all /= np.maximum(np.sum(pm_all * w_fg[None, :], axis=1, keepdims=True), 1e-300)
        kl_all = np.sum(
            w_fg[None, :]
            * np.where(p_tgt_arr > 1e-12, p_tgt_arr * np.log(p_tgt_arr / np.maximum(pm_all, 1e-12)), 0.0),
            axis=1,
        )
        loss = float(mi.bridge_kl_weight * np.sum(w_bins * kl_all))

        phi_3d = schechter_phi_1h_tapered(bq_l1, sch_p, lambda_1h_min=bounds.lambda_1h_min)
        p_3d = p_lob_given_l1h_percolated(
            bq_sl_3d,
            bq_l1,
            sel_p,
            m_rnd,
            params,
            lam_rnd_fn=lam_rnd_fn,
            dln_lrnd_fn=dln_lrnd_fn,
            xi_bundle=xi_bundle,
            cache_tag=cache_tag,
        )
        i_b = np.maximum(np.sum(phi_3d * p_3d * bq_sw_dl1, axis=(1, 2)), 1e-30)
        phi = n_tot / float(np.sum(i_b))
        n_pred = i_b * phi
        ll_cnt = float(np.sum(n_obs_all * np.log(n_pred / n_obs_all) - (n_pred - n_obs_all)))
        p_sch = (
            0.5 * ((math.exp(float(th[5])) - sch_init["lambda_star"]) / 8.0) ** 2
            + 0.5 * ((float(th[6]) - sch_init["alpha_schechter"]) / 0.15) ** 2
        )
        return loss - mi.bridge_counts_weight * ll_cnt + p_sch

    x0_c = [
        math.log(2.5),
        0.56,
        math.log(0.65),
        0.02,
        math.log(0.20),
        math.log(max(sch_init["lambda_star"], 15.0)),
        sch_init["alpha_schechter"],
    ]
    bnds_c = [
        (math.log(0.15), math.log(25.0)),
        (0.20, 1.10),
        (math.log(0.20), math.log(1.20)),
        (-0.30, 0.30),
        (math.log(bounds.beta_local_min), math.log(1.20)),
        (math.log(12.0), math.log(120.0)),
        (-3.2, -1.0),
    ]
    res = optimize.minimize(obj_corr, x0_c, method="L-BFGS-B", bounds=bnds_c)
    sel_rec = {
        "lambda_lss_lambda20": math.exp(float(res.x[0])),
        "beta_mu_2h": float(res.x[1]),
        "sigma_ln_lambda_2h_lambda20": math.exp(float(res.x[2])),
        "gamma_sigma_2h": float(res.x[3]),
        "beta_local_env": max(math.exp(float(res.x[4])), bounds.beta_local_min),
    }
    mu_y2, _, a20, mu20 = eval_sightline_kernel_params(
        np.array([20.0]), sel_rec, params,
        lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle,
    )
    sel_rec["mu20_phys"] = float(mu20[0])
    sel_rec["mu_ln20"] = float(mu_y2[0])
    sel_rec["a20"] = float(a20[0])
    return sel_rec


@timed
def deconvolve_cluster_slice(
    stack: FullSkyRichnessStack,
    cal: RichnessProfileCalibration,
    z_bin: RedshiftBinSpec,
    cfg: AnalysisConfig,
    params: SelectionModelParams,
) -> MemberRichnessInference:
    """Strictly blind per-cluster lambda_1h posterior deconvolution for one redshift slice."""
    t0 = time.perf_counter()
    phys = params.physics_assumptions
    bounds = params.domain_bounds
    cov_p = params.covariance
    priors = params.calibration_priors
    mi = params.member_richness_inference
    opt_p = params.optimizer
    quad_p = params.quadrature

    prof_p = cal.profile_params
    sch_p = cal.schechter_params
    sel_p = cal.sightline_params
    stage_a_b_bg = cal.b_bg_stack
    m_rnd = float(cal.blind_prior_obs["m_rnd_l1_20"])
    cache_tag = (
        f"{cfg.run.tag}_{cal.z_label}_{int(phys.estimate_eta_R_from_randoms)}"
        f"{int(phys.use_pmem_invariant_response)}{int(phys.use_correlated_sightline_kernel)}"
        f"{int(phys.float_local_lambda_rnd)}{int(phys.use_two_way_corr_1h_2h)}"
    )

    z = stack.z_lam
    lob = stack.lam_ob
    sc_bin = stack.sc_bin
    n_s = len(stack.s_mid_list)
    sc_z_med = np.array(
        [float(np.median(z[sc_bin == sb])) if np.any(sc_bin == sb) else float("nan") for sb in range(n_s)],
        dtype=np.float64,
    )
    ok_sc = np.isfinite(sc_z_med)
    s_cont = CubicSpline(sc_z_med[ok_sc], stack.s_mid_list[ok_sc], extrapolate=True)(z)

    ctx = build_slice_context(stack, z_bin, cfg, params)
    n_rings = int(ctx["n_rings"])
    n_in = int(ctx["n_aperture_annuli"])
    n_dsb = int(ctx["n_color_bands"])
    n_cell = int(ctx["n_cells"])
    ds_widths = ctx["Delta_s_widths"]
    rs_band_mask = np.tile(np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64), n_rings)

    bh_sp = ctx["bh_spline_l1h"]
    lam_rnd_fn, dln_lrnd_fn = build_lam_rnd_spline(ctx["bins"])
    eta_R_fn, _ = compute_blind_eta_R_spline(ctx, params, prof_p=prof_p)
    xi_bundle = build_blind_xi_predictor(ctx, params, eta_R_fn=eta_R_fn, prof_p=prof_p)

    fg_ok = (
        np.all(stack.fg_ring > cfg.profile_grid.cluster_fracgood_min, axis=1)
        & (stack.fg_cen > cfg.profile_grid.cluster_fracgood_min)
        & np.all(stack.area_ring_eff > 1e-6, axis=1)
    )
    m_z = fg_ok & (z >= z_bin.z_min) & (z < z_bin.z_max) & (lob >= bounds.lambda_cut_min) & (lob < bounds.lambda_ob_max)
    idx_z = np.where(m_z)[0].astype(np.int64)
    loc_of_cat = np.full(len(z), -1, dtype=np.int32)
    loc_of_cat[idx_z] = np.arange(len(idx_z), dtype=np.int32)

    nbr_t = _build_slice_neighbor_templates(stack, idx_z, prof_p, s_cont, cfg, params)

    bin_ctx: list[dict[str, Any]] = []
    g_mat = np.zeros((3, 3), dtype=np.float64)
    g_rhs = np.zeros(3, dtype=np.float64)
    n_knots = quad_p.n_knots_lambda_1h_inference

    for b in ctx["bins"]:
        lob_m = float(b["lob_mean"])
        mb = fg_ok & (z >= z_bin.z_min) & (z < z_bin.z_max) & (lob >= b["llo"]) & (lob < b["lhi"])
        idx_mb = np.where(mb)[0].astype(np.int64)
        loc_mb = loc_of_cat[idx_mb]

        l1_m, dl1_m = gl_lambda_1h_nodes(lob_m, l1_lo=bounds.lambda_1h_min, order=quad_p.gl_order_lambda_1h)
        w_post = (
            schechter_phi_1h_tapered(l1_m, sch_p, lambda_1h_min=bounds.lambda_1h_min)
            * p_lob_given_l1h_percolated(
                lob_m, l1_m, sel_p, m_rnd, params,
                lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, cache_tag=cache_tag,
            )
            * dl1_m
        )
        w_post /= max(float(np.sum(w_post)), 1e-300)
        l1_piv = float(np.sum(w_post * l1_m))

        hi_k = max(float(b["lob"].max()), 1.15 * float(b["lhi"]) if b["lhi"] < 120.0 else 360.0)
        k_l1 = np.geomspace(bounds.lambda_1h_min, hi_k, n_knots, dtype=np.float64)
        base_k, _, _, c_k, sel_u_k, _, _ = eval_radial_profile_batch(
            b,
            k_l1,
            prof_p,
            bh_sp,
            params,
            n_rings=n_rings,
            n_aperture_annuli=n_in,
            n_color_bands=n_dsb,
            Delta_s_widths=ds_widths,
            use_rho_scaling=True,
            compute_cov=True,
        )
        _, _, _, mu2h_k = eval_sightline_kernel_params(
            k_l1, sel_p, params,
            lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle,
            use_calibration_floor=False, return_det_mean=True,
        )
        if not phys.use_pmem_invariant_response:
            mu_k = base_k + ((lob_m - k_l1 - mu2h_k) * prof_p["alpha_2h"])[:, None] * sel_u_k
            spl_mu = CubicSpline(k_l1, mu_k, axis=0, extrapolate=True)
            spl_base = None
            spl_slope = None
            spl_mu2h = None
        else:
            k_aper, k_lss = compute_pmem_invariant_kernels(
                b, prof_p["p_perc"], params, n_rings=n_rings, n_color_bands=n_dsb
            )
            corr_12_k, d_lam_k, _, eta_k = compute_frame_a_corr_1h_2h(
                k_l1, mu2h_k, xi_bundle, dln_lrnd_fn, params
            )
            f_rnd_k = np.clip(lam_rnd_fn(k_l1 + mu2h_k) / np.maximum(mu2h_k, 0.10), 0.2, 1.0)
            amp_k = 1.0 + (1.0 / np.maximum(1.0 - eta_k, 1.0 - bounds.eta_R_max) - 1.0)[:, None] * rs_band_mask[None, :]
            k_2h_k = (k_aper[None, :] + f_rnd_k[:, None] * k_lss[None, :]) * amp_k
            slope_k = k_2h_k / np.maximum(d_lam_k * (1.0 - corr_12_k * corr_12_k), 1e-6)[:, None]
            mu_k = base_k + (lob_m - k_l1 - mu2h_k)[:, None] * slope_k
            log_k_l1 = np.log(k_l1)
            spl_mu = CubicSpline(k_l1, mu_k, axis=0, extrapolate=True)
            spl_base = PchipInterpolator(log_k_l1, base_k, axis=0, extrapolate=True)
            spl_slope = PchipInterpolator(log_k_l1, slope_k, axis=0, extrapolate=True)
            spl_mu2h = PchipInterpolator(log_k_l1, mu2h_k, extrapolate=True)

        l1_piv_c = float(np.clip(l1_piv, k_l1[0], k_l1[-1]))
        ih = int(np.clip(np.searchsorted(k_l1, l1_piv_c), 1, len(k_l1) - 1))
        il = ih - 1
        fr = (l1_piv_c - k_l1[il]) / max(k_l1[ih] - k_l1[il], 1e-9)
        c_piv_raw = (1.0 - fr) * c_k[il] + fr * c_k[ih]
        c_piv = 0.5 * (c_piv_raw + c_piv_raw.T)
        if not phys.use_pmem_invariant_response or spl_slope is None:
            sel_piv = prof_p["alpha_2h"] * ((1.0 - fr) * sel_u_k[il] + fr * sel_u_k[ih])
        else:
            sel_piv = spl_slope(math.log(max(l1_piv_c, bounds.lambda_1h_min)))

        cf_piv = cho_factor(c_piv, lower=True, check_finite=False)
        c_piv_inv = cho_solve(cf_piv, np.eye(n_cell), check_finite=False)

        dlob_i = b["lob"] - lob_m
        n_adj = b["n_exc"] - dlob_i[:, None] * sel_piv[None, :]
        g_piv = spl_mu.derivative(1)(l1_piv_c)
        cinv_g = c_piv_inv @ g_piv
        w_fix = cinv_g / max(float(np.linalg.norm(cinv_g)), 1e-12)
        cw = c_piv @ w_fix
        wcw = max(float(np.dot(w_fix, cw)), 1e-12)
        p_perp = np.eye(n_cell) - np.outer(cw, w_fix) / wcw
        w_perp = 0.5 * (p_perp.T @ c_piv_inv @ p_perp + (p_perp.T @ c_piv_inv @ p_perp).T)

        tp_c = nbr_t["T_poor"][loc_mb] - nbr_t["T_poor"][loc_mb].mean(axis=0, keepdims=True)
        tr_c = nbr_t["T_rich"][loc_mb] - nbr_t["T_rich"][loc_mb].mean(axis=0, keepdims=True)
        rc_frac = nbr_t["f_rich_core"][loc_mb]
        tperc_c = (rc_frac - rc_frac.mean())[:, None] * np.maximum(base_k[0], 0.0)[None, :]
        y_c = n_adj - n_adj.mean(axis=0, keepdims=True)
        basis = [tp_c, tr_c, tperc_c]
        w_basis = [bm @ w_perp for bm in basis]
        for a_i in range(3):
            g_rhs[a_i] += float(np.sum(y_c * w_basis[a_i]))
            for b_i in range(3):
                g_mat[a_i, b_i] += float(np.sum(basis[b_i] * w_basis[a_i]))

        bg_cell = stack.rnd_mean_s[stack.sc_bin[idx_mb]] / b["g_cell"][None, :]
        area_b = stack.area_ring_eff[idx_mb]
        asc_cell = np.repeat(area_b / np.maximum(b["area_med"][None, :], 1e-6), n_dsb, axis=1)
        n_tot_cell = stack.n_tot_cell[idx_mb] / b["g_cell"][None, :]

        bin_ctx.append(
            {
                "b": b,
                "idx_mb": idx_mb,
                "l1_piv": l1_piv_c,
                "spl_mu": spl_mu,
                "sel_piv": sel_piv,
                "spl_base": spl_base,
                "spl_slope": spl_slope,
                "spl_mu2h": spl_mu2h,
                "Tp_c": tp_c,
                "Tr_c": tr_c,
                "Tperc_c": tperc_c,
                "n_nbr_x2": nbr_t["n_nbr_x2"][loc_mb],
                "bg_cell": bg_cell,
                "asc_cell": asc_cell,
                "n_tot_cell": n_tot_cell,
            }
        )

    alpha_poor, alpha_rich, alpha_perc = [
        float(v) for v in np.linalg.solve(g_mat + mi.neighbor_template_ridge * np.eye(3), g_rhs)
    ]

    rng = np.random.default_rng(5000 + z_bin.covariance_bin_idx)
    n_gl_inf = quad_p.gl_order_member_inference
    xg_inf, wg_inf = np.polynomial.legendre.leggauss(n_gl_inf)
    fg, w_fg = gl_unit_nodes(0.005, 0.995, order=n_gl_inf)
    f_cont_grid = 1.0 - fg

    out_lists: dict[str, list[Any]] = {
        k: []
        for k in (
            "cluster_idx", "cluster_id", "ra_deg", "dec_deg", "z_lam", "lam_ob", "R_lam_hiMpc",
            "lam_1h_mean", "lam_1h_median", "lam_1h_mode", "lam_1h_std", "lam_1h_q16", "lam_1h_q84",
            "lam_1h_draw", "lam_1h_hyb_mean", "lam_1h_hyb_draw", "lam_1h_freq",
            "chi2_profile", "n_valid_rings", "b_bg_local", "n_neighbors", "bin_idx", "quality_flag",
        )
    }
    deconv_bins: list[dict[str, Any]] = []
    lag_bnd_weighted: float = 0.0
    lag_bim_weighted: float = 0.0
    lag_n_tot: int = 0
    dof_profile = float(max(n_cell - 1, 1))

    for bc in bin_ctx:
        b = bc["b"]
        idx_mb = bc["idx_mb"]
        n_b = int(b["N"])
        bin_lbl = f"[{int(b['llo'])},{int(b['lhi'])})"
        b_bg_b = float(stage_a_b_bg.get(bin_lbl, {}).get("b_bg", 1.0)) if phys.float_local_lambda_rnd else 1.0
        n_sup = alpha_poor * bc["Tp_c"] + alpha_rich * bc["Tr_c"] + alpha_perc * bc["Tperc_c"]
        dlob_i = b["lob"] - b["lob_mean"]
        asc_safe = np.maximum(bc["asc_cell"], 0.25)
        bg_safe = np.maximum(bc["bg_cell"], 1e-6)
        bg_eff = b_bg_b * bg_safe
        add_i = (dlob_i[:, None] * bc["sel_piv"][None, :] + n_sup) / asc_safe
        n_sup_scaled = n_sup / asc_safe
        ratio_obs = bc["n_tot_cell"] / bg_safe

        def _eval_mu_raw_vec(idx_s: IntArray, l1_vals: FloatArray) -> FloatArray:
            is_2d = l1_vals.ndim == 2
            if not phys.use_pmem_invariant_response or bc["spl_base"] is None:
                if is_2d:
                    m_s, n_g = l1_vals.shape
                    mu_lin = bc["spl_mu"](l1_vals.ravel()).reshape(m_s, n_g, n_cell)
                    return bg_eff[idx_s][:, None, :] + mu_lin / asc_safe[idx_s][:, None, :] + add_i[idx_s][:, None, :]
                mu_lin = bc["spl_mu"](l1_vals)
                return bg_eff[idx_s] + mu_lin / asc_safe[idx_s] + add_i[idx_s]
            lob_s = b["lob"][idx_s]
            if is_2d:
                m_s, n_g = l1_vals.shape
                log_flat = np.log(np.clip(l1_vals.ravel(), bounds.lambda_1h_min, bounds.lambda_ob_max))
                base_v = bc["spl_base"](log_flat).reshape(m_s, n_g, n_cell)
                slope_v = bc["spl_slope"](log_flat).reshape(m_s, n_g, n_cell)
                mu2h_v = bc["spl_mu2h"](log_flat).reshape(m_s, n_g)
                exc_v = lob_s[:, None] - l1_vals - mu2h_v
                mu_lin = base_v + exc_v[:, :, None] * slope_v
                mu_raw = bg_eff[idx_s][:, None, :] + mu_lin / asc_safe[idx_s][:, None, :] + n_sup_scaled[idx_s][:, None, :]
                return np.maximum(mu_raw, bounds.n_lambda_bkg_min * bg_eff[idx_s][:, None, :])
            log_v = np.log(np.clip(l1_vals, bounds.lambda_1h_min, bounds.lambda_ob_max))
            base_v = bc["spl_base"](log_v)
            slope_v = bc["spl_slope"](log_v)
            mu2h_v = bc["spl_mu2h"](log_v)
            exc_v = lob_s - l1_vals - mu2h_v
            mu_lin = base_v + exc_v[:, None] * slope_v
            mu_raw = bg_eff[idx_s] + mu_lin / asc_safe[idx_s] + n_sup_scaled[idx_s]
            return np.maximum(mu_raw, bounds.n_lambda_bkg_min * bg_eff[idx_s])

        logl_sp = np.empty((n_b, len(fg)), dtype=np.float64)
        c2_prof_b = np.empty(n_b, dtype=np.float64)
        lh_hyb = np.empty(n_b, dtype=np.float64)
        lh_hyb_draw = np.empty(n_b, dtype=np.float64)
        lh_2comp = np.empty(n_b, dtype=np.float64)
        lh_med = np.empty(n_b, dtype=np.float64)
        lh_std = np.empty(n_b, dtype=np.float64)
        lh_q16 = np.empty(n_b, dtype=np.float64)
        lh_q84 = np.empty(n_b, dtype=np.float64)
        lh_draw = np.empty(n_b, dtype=np.float64)
        lh_fq = np.empty(n_b, dtype=np.float64)
        lh_lag = np.empty(n_b, dtype=np.float64)

        fold_cache: list[tuple[IntArray, IntArray, FloatArray, FloatArray, FloatArray, FloatArray]] = []
        fold_lag_bnd: list[float] = []
        fold_lag_bim: list[float] = []
        perm = rng.permutation(n_b)
        f0, f1 = perm[: n_b // 2], perm[n_b // 2 :]
        sigma_b_cls = float(b["sigma_b_cls"])

        for tr, te in [(f0, f1), (f1, f0)]:
            n_tr = len(tr)
            a_b = np.array(
                [_fit_shifted_lognormal_offset_1d(ratio_obs[tr, k], a_min=mi.two_component_weight_min) for k in range(n_cell)],
                dtype=np.float64,
            )
            y_obs = np.log(np.maximum(ratio_obs + a_b[None, :], 1e-4))
            mu_piv_raw = _eval_mu_raw_vec(tr, np.full(n_tr, bc["l1_piv"], dtype=np.float64))
            r_tr = y_obs[tr] - np.log(np.maximum(mu_piv_raw / bg_safe[tr] + a_b[None, :], 1e-4))
            c_use = np.cov(r_tr, rowvar=False)
            c_use = 0.5 * (c_use + c_use.T) + cov_p.cov_diag_jitter * np.eye(n_cell)
            hart = max((n_tr - float(n_cell + 2)) / max(n_tr - 1.0, 1.0), cov_p.hartlap_factor_min)
            v_bg_piv = np.mean(bg_safe[tr] / np.maximum(mu_piv_raw + a_b[None, :] * bg_safe[tr], 1e-6), axis=0)

            def _make_cinv(c_u: FloatArray) -> FloatArray:
                cf_u = cho_factor(c_u, lower=True, check_finite=False)
                cinv = hart * cho_solve(cf_u, np.eye(n_cell), check_finite=False)
                if phys.use_woodbury_background_update and phys.float_local_lambda_rnd and sigma_b_cls > 0.0:
                    cv = cinv @ v_bg_piv
                    denom = (1.0 / (sigma_b_cls ** 2)) + float(v_bg_piv @ cv)
                    cinv = cinv - np.outer(cv, cv) / max(denom, 1e-12)
                    cinv = 0.5 * (cinv + cinv.T)
                return cinv

            def _c2_eval(idx_s: IntArray, c_u: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
                lob_s = b["lob"][idx_s]
                f_lo = np.minimum(bounds.lambda_1h_min / np.maximum(lob_s, 1.5), 0.35)
                f_hi = 0.995
                half = 0.5 * (f_hi - f_lo)[:, None]
                mid = 0.5 * (f_hi + f_lo)[:, None]
                f_g = mid + half * xg_inf[None, :]
                w_g = half * wg_inf[None, :]
                l1_g = lob_s[:, None] * f_g
                c_inv = _make_cinv(c_u)
                diag_cu = np.diag(c_u)[None, None, :]
                m_tot = len(idx_s)
                c2_out = np.empty((m_tot, len(xg_inf)), dtype=np.float64)
                blk = 4096
                for s0 in range(0, m_tot, blk):
                    s1 = min(s0 + blk, m_tot)
                    idx_c = idx_s[s0:s1]
                    mu_raw = _eval_mu_raw_vec(idx_c, l1_g[s0:s1])
                    mu_y = np.log(np.maximum(mu_raw / bg_safe[idx_c][:, None, :] + a_b[None, None, :], 1e-4)) - 0.5 * diag_cu
                    res = y_obs[idx_c][:, None, :] - mu_y
                    c2_out[s0:s1] = np.sum((res @ c_inv) * res, axis=-1)
                return f_g, w_g, l1_g, c2_out, c_inv

            for _ in range(2):
                _, w_gt, l1_gt, c2_t, _ = _c2_eval(tr, c_use)
                lp_hyb_t = (
                    np.log(np.maximum(schechter_phi_1h_tapered(l1_gt, sch_p, lambda_1h_min=bounds.lambda_1h_min), 1e-300))
                    + np.log(
                        np.maximum(
                            p_lob_given_l1h_percolated(
                                b["lob"][tr][:, None], l1_gt, sel_p, m_rnd, params,
                                lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, cache_tag=cache_tag,
                            ),
                            1e-300,
                        )
                    )
                )
                lpt_t = lp_hyb_t - 0.5 * c2_t + np.log(np.maximum(w_gt, 1e-300))
                lpt_t -= np.max(lpt_t, axis=1, keepdims=True)
                wp_t = np.exp(lpt_t)
                wp_t /= np.maximum(np.sum(wp_t, axis=1, keepdims=True), 1e-300)
                lh_tr = np.sum(wp_t * l1_gt, axis=1)
                mu_tr_raw = _eval_mu_raw_vec(tr, lh_tr)
                r_tr = y_obs[tr] - (np.log(np.maximum(mu_tr_raw / bg_safe[tr] + a_b[None, :], 1e-4)) - 0.5 * np.diag(c_use)[None, :])
                c_use = np.cov(r_tr, rowvar=False)
                c_use = 0.5 * (c_use + c_use.T) + cov_p.cov_diag_jitter * np.eye(n_cell)

            f_ge, w_ge, l1_ge, c2_e, c_inv_e = _c2_eval(te, c_use)
            log_w_ge = np.log(np.maximum(w_ge, 1e-300))

            l1_fg_raw = b["lob"][te][:, None] * fg[None, :]
            l1_fg = np.maximum(l1_fg_raw, bounds.lambda_1h_min)
            diag_cu_e = np.diag(c_use)[None, None, :]
            c2_fg = np.empty((len(te), len(fg)), dtype=np.float64)
            blk = 4096
            for s0 in range(0, len(te), blk):
                s1 = min(s0 + blk, len(te))
                te_c = te[s0:s1]
                mu_fg_raw = _eval_mu_raw_vec(te_c, l1_fg[s0:s1])
                mu_fg_y = np.log(np.maximum(mu_fg_raw / bg_safe[te_c][:, None, :] + a_b[None, None, :], 1e-4)) - 0.5 * diag_cu_e
                res_fg = y_obs[te_c][:, None, :] - mu_fg_y
                c2_fg[s0:s1] = np.sum((res_fg @ c_inv_e) * res_fg, axis=-1)
            logl_sp[te] = np.where(l1_fg_raw >= bounds.lambda_1h_min, -0.5 * c2_fg, -1e9)

            lp_hyb_e = (
                np.log(np.maximum(schechter_phi_1h_tapered(l1_ge, sch_p, lambda_1h_min=bounds.lambda_1h_min), 1e-300))
                + np.log(
                    np.maximum(
                        p_lob_given_l1h_percolated(
                            b["lob"][te][:, None], l1_ge, sel_p, m_rnd, params,
                            lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, cache_tag=cache_tag,
                        ),
                        1e-300,
                    )
                )
            )
            lfq = -0.5 * c2_e + log_w_ge
            lfq -= np.max(lfq, axis=1, keepdims=True)
            wf = np.exp(lfq)
            wf /= np.maximum(np.sum(wf, axis=1, keepdims=True), 1e-300)
            lh_fq[te] = np.sum(wf * l1_ge, axis=1)

            if phys.use_lagrange_mode_constraint:
                l_star_te, fbnd_te, fbim_te = _lagrange_3pt_peak(l1_ge, c2_e)
                lh_lag[te] = l_star_te
                fold_lag_bnd.append(fbnd_te)
                fold_lag_bim.append(fbim_te)
            else:
                lh_lag[te] = lh_fq[te]

            lpt_h = lp_hyb_e - 0.5 * c2_e + log_w_ge
            lpt_h -= np.max(lpt_h, axis=1, keepdims=True)
            wp_h = np.exp(lpt_h)
            wp_h /= np.maximum(np.sum(wp_h, axis=1, keepdims=True), 1e-300)
            lh_h_te = np.sum(wp_h * l1_ge, axis=1)
            lh_hyb[te] = lh_h_te

            cdf_h = np.cumsum(wp_h, axis=1)
            cdf_h /= np.maximum(cdf_h[:, -1:], 1e-300)
            u_h = rng.uniform(size=len(te))
            lh_hyb_draw[te] = _vectorized_inv_cdf(u_h, cdf_h, l1_ge)

            mu_te_raw = _eval_mu_raw_vec(te, lh_h_te)
            r_te = y_obs[te] - (np.log(np.maximum(mu_te_raw / bg_safe[te] + a_b[None, :], 1e-4)) - 0.5 * np.diag(c_use)[None, :])
            c2_prof_b[te] = np.sum((r_te @ c_inv_e) * r_te, axis=-1) / dof_profile
            fold_cache.append((tr, te, f_ge, w_ge, l1_ge, c2_e))

        # Out-of-sample 2-component deconvolution on f_cont | lam_ob
        sub_lob = b["lob"][:: max(n_b // 400, 1)]
        l1_sub_raw = sub_lob[:, None] * fg[None, :]
        l1_sub = np.maximum(l1_sub_raw, bounds.lambda_1h_min)
        p_sub = np.where(
            l1_sub_raw >= bounds.lambda_1h_min,
            schechter_phi_1h_tapered(l1_sub, sch_p, lambda_1h_min=bounds.lambda_1h_min)
            * p_lob_given_l1h_percolated(
                sub_lob[:, None], l1_sub, sel_p, m_rnd, params,
                lam_rnd_fn=lam_rnd_fn, dln_lrnd_fn=dln_lrnd_fn, xi_bundle=xi_bundle, cache_tag=cache_tag,
            ),
            0.0,
        )
        p_sub /= np.maximum(np.sum(p_sub * w_fg[None, :], axis=1, keepdims=True), 1e-300)
        p_a = np.mean(p_sub, axis=0)
        p_a /= max(float(np.sum(p_a * w_fg)), 1e-300)
        p_a_safe = np.maximum(p_a, 1e-12)
        p_a_safe /= float(np.sum(p_a_safe * w_fg))
        f_cont_mean_a = float(np.clip(np.sum(f_cont_grid * p_a * w_fg), 0.08, 0.85))
        l1_m_grid = b["lob_mean"] * fg
        l2_m_grid = b["lob_mean"] * f_cont_grid
        perc_m = percolation_survival(l1_m_grid, l2_m_grid, m_rnd, params.percolation)

        m_sp = logl_sp - np.max(logl_sp, axis=1, keepdims=True)
        l_sp = np.exp(m_sp)
        l_sp /= np.maximum(np.sum(l_sp * w_fg[None, :], axis=1)[:, None], 1e-300)
        w_kl_b = float(np.clip(priors.weight_kl_member_inference * ((3500.0 / max(n_b, 200)) ** 0.35), 0.80, 3.5))

        def _unpack_2comp(th: FloatArray) -> tuple[float, float, float, float, float, float, float]:
            w1_v = 1.0 / (1.0 + math.exp(-float(th[0])))
            u2 = 1.0 / (1.0 + math.exp(-float(th[1])))
            s1_v, a1_v = math.exp(float(th[2])), math.exp(float(th[3]))
            u1 = 1.0 / (1.0 + math.exp(-float(th[4])))
            s2_v, a2_v = math.exp(float(th[5])), math.exp(float(th[6]))
            fc_m2 = 0.02 + 0.84 * u2
            fc_m1 = fc_m2 + (0.93 - fc_m2) * u1
            return w1_v, math.log(fc_m1 + a1_v), s1_v, a1_v, math.log(fc_m2 + a2_v), s2_v, a2_v

        bnds_2s = [
            (-3.8, 2.5),
            (-4.2, 3.8), (math.log(0.16), math.log(1.30)), (math.log(0.03), math.log(1.50)),
            (-4.2, 3.8), (math.log(0.16), math.log(1.30)), (math.log(0.03), math.log(1.50)),
        ]
        fc_m2_0 = float(np.clip(0.85 * f_cont_mean_a, 0.05, 0.72))
        u2_0 = float(np.clip((fc_m2_0 - 0.02) / 0.84, 0.05, 0.95))
        fc_m1_0 = float(np.clip(max(1.35 * f_cont_mean_a, fc_m2_0 + 0.16), fc_m2_0 + 0.05, 0.86))
        u1_0 = float(np.clip((fc_m1_0 - fc_m2_0) / max(0.93 - fc_m2_0, 0.05), 0.05, 0.95))
        inits = [
            [
                math.log(0.22 / 0.78), math.log(u2_0 / (1.0 - u2_0)), math.log(0.32), math.log(0.12),
                math.log(u1_0 / (1.0 - u1_0)), math.log(0.30), math.log(0.14),
            ],
            [math.log(0.45 / 0.55), -1.0, math.log(0.38), math.log(0.10), 0.2, math.log(0.28), math.log(0.18)],
        ]

        def _fit_2comp_on_indices(idx_fit: IntArray) -> tuple[float, float, float, float, float, float, float]:
            l_sub = l_sp[idx_fit]

            def _nll(th: FloatArray) -> float:
                w1_v, mu1_v, s1_v, a1_v, mu2_v, s2_v, a2_v = _unpack_2comp(th)
                p1 = shifted_lognormal_fcont_pdf(f_cont_grid, mu1_v, s1_v, a1_v)
                p2 = shifted_lognormal_fcont_pdf(f_cont_grid, mu2_v, s2_v, a2_v)
                pdf = np.where(l1_m_grid >= bounds.lambda_1h_min, (w1_v * p1 + (1.0 - w1_v) * p2) * perc_m, 0.0)
                pdf /= max(float(np.sum(pdf * w_fg)), 1e-12)
                marg = l_sub @ (pdf * w_fg)
                ll_mean = float(np.mean(np.log(np.maximum(marg, 1e-300))))
                kl = float(np.sum(w_fg * np.where(pdf > 1e-12, pdf * np.log(np.maximum(pdf, 1e-12) / p_a_safe), 0.0)))
                return -ll_mean + w_kl_b * kl

            best = None
            for x_st in inits:
                cand = optimize.minimize(
                    _nll, x_st, method="L-BFGS-B", bounds=bnds_2s,
                    options={"maxiter": opt_p.deconvolution_maxiter, "ftol": 1e-10, "gtol": 1e-6},
                )
                if best is None or cand.fun < best.fun:
                    best = cand
            assert best is not None
            return _unpack_2comp(best.x)

        fold_pdfs: list[FloatArray] = []
        for tr, te, f_ge, w_ge, l1_ge, c2_e in fold_cache:
            w1_f, mu1_f, s1_f, a1_f, mu2_f, s2_f, a2_f = _fit_2comp_on_indices(tr)
            pdf_f_fg = np.where(
                l1_m_grid >= bounds.lambda_1h_min,
                (
                    w1_f * shifted_lognormal_fcont_pdf(f_cont_grid, mu1_f, s1_f, a1_f)
                    + (1.0 - w1_f) * shifted_lognormal_fcont_pdf(f_cont_grid, mu2_f, s2_f, a2_f)
                ) * perc_m,
                0.0,
            )
            pdf_f_fg /= max(float(np.sum(pdf_f_fg * w_fg)), 1e-12)
            fold_pdfs.append(pdf_f_fg)

            f_cont_ge = 1.0 - f_ge
            l2_ge = b["lob"][te][:, None] * f_cont_ge
            p_ge = (
                w1_f * shifted_lognormal_fcont_pdf(f_cont_ge, mu1_f, s1_f, a1_f)
                + (1.0 - w1_f) * shifted_lognormal_fcont_pdf(f_cont_ge, mu2_f, s2_f, a2_f)
            ) * percolation_survival(l1_ge, l2_ge, m_rnd, params.percolation)
            lpt_2 = np.log(np.maximum(p_ge, 1e-300)) - 0.5 * c2_e + np.log(np.maximum(w_ge, 1e-300))
            lpt_2 -= np.max(lpt_2, axis=1, keepdims=True)
            wp_2 = np.exp(lpt_2)
            wp_2 /= np.maximum(np.sum(wp_2, axis=1, keepdims=True), 1e-300)

            mean_te = np.sum(wp_2 * l1_ge, axis=1)
            var_te = np.maximum(np.sum(wp_2 * ((l1_ge - mean_te[:, None]) ** 2), axis=1), 0.0)
            lh_2comp[te] = mean_te
            lh_std[te] = np.sqrt(var_te)

            cdf = np.cumsum(wp_2, axis=1)
            cdf /= np.maximum(cdf[:, -1:], 1e-300)
            u_draw = rng.uniform(size=len(te))
            lh_draw[te] = _vectorized_inv_cdf(u_draw, cdf, l1_ge)
            lh_med[te] = _vectorized_inv_cdf(0.50, cdf, l1_ge)
            lh_q16[te] = _vectorized_inv_cdf(0.158655, cdf, l1_ge)
            lh_q84[te] = _vectorized_inv_cdf(0.841345, cdf, l1_ge)

        w1, mu1, sig1, a1, mu2, sig2, a2 = _fit_2comp_on_indices(np.arange(n_b, dtype=np.int64))
        pdf_2comp = 0.5 * (fold_pdfs[0] + fold_pdfs[1])
        pdf_2comp /= max(float(np.sum(pdf_2comp * w_fg)), 1e-12)

        bin_entry: dict[str, Any] = {
            "li": int(b["li"]),
            "llo": float(b["llo"]),
            "lhi": float(b["lhi"]),
            "N": int(n_b),
            "lob_mean": float(b["lob_mean"]),
            "sigma_b_cls": sigma_b_cls,
            "b_bg_stack": float(b_bg_b),
            "pdf_2comp": pdf_2comp.tolist(),
            "params_2comp": {
                "w1": w1, "mu_f1": mu1, "sig_f1": sig1, "a_f1": a1,
                "mu_f2": mu2, "sig_f2": sig2, "a_f2": a2,
            },
        }
        if phys.use_lagrange_mode_constraint and fold_lag_bnd:
            fbnd_b = float(np.mean(fold_lag_bnd))
            fbim_b = float(np.mean(fold_lag_bim))
            bin_entry["lagrange_diag"] = {"frac_at_boundary": fbnd_b, "frac_bimodal": fbim_b}
            lag_bnd_weighted += fbnd_b * float(n_b)
            lag_bim_weighted += fbim_b * float(n_b)
            lag_n_tot += int(n_b)
        deconv_bins.append(bin_entry)

        out_lists["cluster_idx"].append(idx_mb)
        out_lists["cluster_id"].append(stack.cluster_id[idx_mb])
        out_lists["ra_deg"].append(stack.ra_deg[idx_mb])
        out_lists["dec_deg"].append(stack.dec_deg[idx_mb])
        out_lists["z_lam"].append(stack.z_lam[idx_mb])
        out_lists["lam_ob"].append(b["lob"])
        out_lists["R_lam_hiMpc"].append(b["rlam"])
        out_lists["lam_1h_mean"].append(lh_2comp)
        out_lists["lam_1h_median"].append(lh_med)
        out_lists["lam_1h_mode"].append(lh_lag)
        out_lists["lam_1h_std"].append(lh_std)
        out_lists["lam_1h_q16"].append(lh_q16)
        out_lists["lam_1h_q84"].append(lh_q84)
        out_lists["lam_1h_draw"].append(lh_draw)
        out_lists["lam_1h_hyb_mean"].append(lh_hyb)
        out_lists["lam_1h_hyb_draw"].append(lh_hyb_draw)
        out_lists["lam_1h_freq"].append(lh_fq)
        out_lists["chi2_profile"].append(c2_prof_b)
        out_lists["n_valid_rings"].append(np.full(n_b, n_rings, dtype=np.int64))
        out_lists["b_bg_local"].append(np.full(n_b, b_bg_b, dtype=np.float64))
        out_lists["n_neighbors"].append(bc["n_nbr_x2"])
        out_lists["bin_idx"].append(np.full(n_b, int(b["li"]), dtype=np.int64))
        out_lists["quality_flag"].append(np.zeros(n_b, dtype=np.int64))

    bridge_params = fit_forward_bridge(
        deconv_bins, sch_p, m_rnd, fg, w_fg, params,
        min_llo=z_bin.lambda_ob_min,
        lam_rnd_fn=lam_rnd_fn,
        dln_lrnd_fn=dln_lrnd_fn,
        xi_bundle=xi_bundle,
        cache_tag=cache_tag,
    )
    for db in deconv_bins:
        db.pop("pdf_2comp", None)

    lam_ob_all = np.concatenate(out_lists["lam_ob"])
    lam_1h_mean_all = np.concatenate(out_lists["lam_1h_mean"])
    lam_1h_draw_all = np.concatenate(out_lists["lam_1h_draw"])
    lam_2h_mean_all = np.maximum(lam_ob_all - lam_1h_mean_all, 0.0)
    lam_2h_draw_all = np.maximum(lam_ob_all - lam_1h_draw_all, 0.0)
    f_1h_mean_all = lam_1h_mean_all / np.maximum(lam_ob_all, 1e-6)

    return MemberRichnessInference(
        z_label=cal.z_label,
        z_min=cal.z_min,
        z_max=cal.z_max,
        alpha_poor=alpha_poor,
        alpha_rich=alpha_rich,
        alpha_perc=alpha_perc,
        deconvolution_bins=deconv_bins,
        bridge_params=bridge_params,
        lagrange_diag=(
            {
                "frac_at_boundary": lag_bnd_weighted / max(lag_n_tot, 1),
                "frac_bimodal": lag_bim_weighted / max(lag_n_tot, 1),
            }
            if phys.use_lagrange_mode_constraint
            else None
        ),
        inference_runtime_s=float(time.perf_counter() - t0),
        cluster_idx=np.concatenate(out_lists["cluster_idx"]),
        cluster_id=np.concatenate(out_lists["cluster_id"]),
        ra_deg=np.concatenate(out_lists["ra_deg"]),
        dec_deg=np.concatenate(out_lists["dec_deg"]),
        z_lam=np.concatenate(out_lists["z_lam"]),
        lam_ob=lam_ob_all,
        R_lam_hiMpc=np.concatenate(out_lists["R_lam_hiMpc"]),
        lam_1h_mean=lam_1h_mean_all,
        lam_1h_median=np.concatenate(out_lists["lam_1h_median"]),
        lam_1h_mode=np.concatenate(out_lists["lam_1h_mode"]),
        lam_1h_std=np.concatenate(out_lists["lam_1h_std"]),
        lam_1h_q16=np.concatenate(out_lists["lam_1h_q16"]),
        lam_1h_q84=np.concatenate(out_lists["lam_1h_q84"]),
        lam_1h_draw=lam_1h_draw_all,
        lam_1h_hyb_mean=np.concatenate(out_lists["lam_1h_hyb_mean"]),
        lam_1h_hyb_draw=np.concatenate(out_lists["lam_1h_hyb_draw"]),
        lam_1h_freq=np.concatenate(out_lists["lam_1h_freq"]),
        lam_2h_mean=lam_2h_mean_all,
        lam_2h_draw=lam_2h_draw_all,
        f_1h_mean=f_1h_mean_all,
        chi2_profile=np.concatenate(out_lists["chi2_profile"]),
        n_valid_rings=np.concatenate(out_lists["n_valid_rings"]),
        b_bg_local=np.concatenate(out_lists["b_bg_local"]),
        n_neighbors=np.concatenate(out_lists["n_neighbors"]),
        bin_idx=np.concatenate(out_lists["bin_idx"]),
        quality_flag=np.concatenate(out_lists["quality_flag"]),
        worker_timings={},
    )


def _deconvolve_slice_worker(
    args: tuple[str, str | None, str | None, RichnessProfileCalibration, RedshiftBinSpec, AnalysisConfig, SelectionModelParams],
) -> MemberRichnessInference:
    stack_path, cc_path, cm_path, cal, z_bin, cfg, params = args
    reset_global_timings(enabled=cfg.run.profile_timings)
    stack = read_fullsky_stack(stack_path, color_coord_path=cc_path, color_midpoints_path=cm_path)
    inf = deconvolve_cluster_slice(stack, cal, z_bin, cfg, params)
    inf.worker_timings = snapshot_global_timings()
    return inf


@timed
def deconvolve_all_slices(
    cfg: AnalysisConfig,
    params: SelectionModelParams,
    calibrations: list[RichnessProfileCalibration],
    *,
    stack: FullSkyRichnessStack | None = None,
) -> list[MemberRichnessInference]:
    """Run per-cluster member-richness deconvolution across all calibrated redshift slices."""
    z_bin_map = {zb.label: zb for zb in cfg.binning.z_bins}
    n_wrk = min(cfg.run.max_workers, len(calibrations))
    if n_wrk <= 1 or stack is not None:
        st = stack or read_fullsky_stack(
            cfg.paths.fullsky_stack_path,
            color_coord_path=cfg.paths.color_coord_path,
            color_midpoints_path=cfg.paths.color_midpoints_path,
        )
        return [deconvolve_cluster_slice(st, cal, z_bin_map[cal.z_label], cfg, params) for cal in calibrations]

    tasks = [
        (
            cfg.paths.fullsky_stack_path,
            cfg.paths.color_coord_path,
            cfg.paths.color_midpoints_path,
            cal,
            z_bin_map[cal.z_label],
            cfg,
            params,
        )
        for cal in calibrations
    ]
    with ProcessPoolExecutor(max_workers=n_wrk) as ex:
        results = list(ex.map(_deconvolve_slice_worker, tasks))
    for inf in results:
        merge_timing_snapshot(inf.worker_timings)
    return results
