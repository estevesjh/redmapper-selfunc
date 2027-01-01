"""Adaptive-aperture slope eta_R, p_mem-invariant 2-halo response kernels, and quadrature."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from redmapper_selfunc.cosmology.background import nfw_projected_f_and_g
from redmapper_selfunc.survey.red_sequence import sigma_s_from_color_logits
from redmapper_selfunc.utils.model_parameters import PercolationParams, SelectionModelParams
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]


def pmem_color_quadrature(order: int = 12) -> tuple[FloatArray, FloatArray]:
    """Symmetric Gauss-Legendre nodes and weights on |Delta s| in [0, 2.75]."""
    q, w = np.polynomial.legendre.leggauss(order)
    ds_grid = 2.75 * 0.5 * (q + 1.0)
    dw_grid = 2.75 * 0.5 * w * 2.0
    return ds_grid, dw_grid


def bin_lob_quadrature(lo_e: float, hi_e: float, order: int = 10) -> tuple[FloatArray, FloatArray]:
    """Log-space Gauss-Legendre quadrature nodes and weights on [lo_e, hi_e]."""
    x_g, w_g = np.polynomial.legendre.leggauss(order)
    ln_a, ln_b = math.log(lo_e), math.log(hi_e)
    ln_g = 0.5 * (ln_a + ln_b) + 0.5 * (ln_b - ln_a) * x_g
    lob_g = np.exp(ln_g)
    wts = 0.5 * (ln_b - ln_a) * w_g * lob_g
    return lob_g, wts


def gl_lambda_1h_nodes(lob_val: float, l1_lo: float = 1.0, order: int = 24) -> tuple[FloatArray, FloatArray]:
    """Log-space Gauss-Legendre nodes strictly inside [l1_lo, lob_val]."""
    x_g, w_g = np.polynomial.legendre.leggauss(order)
    hi_log = math.log(max(float(lob_val), l1_lo + 1e-4))
    lo_log = math.log(l1_lo)
    half = 0.5 * (hi_log - lo_log)
    mid = 0.5 * (hi_log + lo_log)
    l1 = np.exp(mid + half * x_g)
    dl1 = half * w_g * l1
    return l1, dl1


def gl_unit_nodes(lo: float = 0.005, hi: float = 0.995, order: int = 96) -> tuple[FloatArray, FloatArray]:
    """Gauss-Legendre nodes and weights on [lo, hi]."""
    xg, wg = np.polynomial.legendre.leggauss(order)
    return 0.5 * (hi - lo) * xg + 0.5 * (hi + lo), 0.5 * (hi - lo) * wg


def build_lam_rnd_spline(
    bins: list[dict[str, Any]],
) -> tuple[Callable[[FloatArray | float], FloatArray], Callable[[FloatArray | float], FloatArray]]:
    """Build smooth PCHIP splines for lambda_rnd(lambda_ob) and d ln(lambda_rnd) / d ln(lambda_ob)."""
    lob_b = np.array([float(b["lob_mean"]) for b in bins], dtype=np.float64)
    lrnd_b = np.array([max(float(b["lam_rnd"]), 1e-4) for b in bins], dtype=np.float64)
    order = np.argsort(lob_b)
    log_x = np.log(lob_b[order])
    log_y = np.log(lrnd_b[order])

    spl = PchipInterpolator(log_x, log_y, extrapolate=False)
    dspl = spl.derivative(1)
    sl_lo = float(np.clip((log_y[1] - log_y[0]) / max(log_x[1] - log_x[0], 1e-6), 0.35, 1.00))
    sl_hi = float(np.clip((log_y[-1] - log_y[-2]) / max(log_x[-1] - log_x[-2], 1e-6), 0.35, 1.00))
    x_min, x_max = float(log_x[0]), float(log_x[-1])
    y_min, y_max = float(log_y[0]), float(log_y[-1])

    def lam_rnd_fn(lob_val: FloatArray | float) -> FloatArray:
        lx = np.log(np.maximum(np.asarray(lob_val, dtype=np.float64), 0.5))
        ly = np.empty_like(lx, dtype=np.float64)
        m_lo = lx < x_min
        m_hi = lx > x_max
        m_in = (~m_lo) & (~m_hi)
        if np.any(m_in):
            ly[m_in] = spl(lx[m_in])
        if np.any(m_lo):
            ly[m_lo] = y_min + sl_lo * (lx[m_lo] - x_min)
        if np.any(m_hi):
            ly[m_hi] = y_max + sl_hi * (lx[m_hi] - x_max)
        return np.exp(ly)

    def dln_fn(lob_val: FloatArray | float) -> FloatArray:
        lx = np.log(np.maximum(np.asarray(lob_val, dtype=np.float64), 0.5))
        dy = np.empty_like(lx, dtype=np.float64)
        m_lo = lx < x_min
        m_hi = lx > x_max
        m_in = (~m_lo) & (~m_hi)
        if np.any(m_in):
            dy[m_in] = dspl(lx[m_in])
        if np.any(m_lo):
            dy[m_lo] = sl_lo
        if np.any(m_hi):
            dy[m_hi] = sl_hi
        return np.clip(dy, 0.35, 1.00)

    return lam_rnd_fn, dln_fn


@timed
def compute_blind_eta_R_spline(
    ctx: dict[str, Any],
    params: SelectionModelParams,
    *,
    prof_p: dict[str, float] | None = None,
) -> tuple[Callable[[FloatArray | float], FloatArray], list[dict[str, float]]]:
    """Compute the two-piece blind adaptive-aperture slope eta_R(lambda_ob, z).

    Term 1 integrates p(1 - p) over the inner aperture annuli and central disc;
    Term 2 evaluates boundary inflow across x = 1.0 interpolating rings 4 and 5.
    """
    z_eff = float(ctx["z_eff"])
    n_rings = int(ctx["n_rings"])
    n_in = int(ctx["n_aperture_annuli"])
    n_dsb = int(ctx["n_color_bands"])
    ds_widths = np.asarray(ctx["Delta_s_widths"], dtype=np.float64)
    eta_max = params.domain_bounds.eta_R_max

    rs_nfw = 0.15 * (1.0 + z_eff)
    if prof_p is None:
        sig_s = 0.85
    else:
        sig_s = sigma_s_from_color_logits(
            prof_p["logit_f_blue_mid"],
            prof_p["logit_f_red_mid"],
            prof_p["logit_f_far_wing"],
            ds_widths,
        )

    pmem_ds, pmem_dw = pmem_color_quadrature(params.quadrature.gl_order_pmem)
    g_ds = np.exp(-0.5 * (pmem_ds / sig_s) ** 2) / (math.sqrt(2.0 * math.pi) * sig_s)
    g_ds_n = g_ds / max(float(np.sum(g_ds * pmem_dw)), 1e-6)

    lob_list: list[float] = []
    eta_list: list[float] = []
    tab: list[dict[str, float]] = []

    for b in ctx["bins"]:
        lob_m = float(b["lob_mean"])
        rlam = float(b["rlam_med"])
        x_ap = rlam / rs_nfw
        f_ap, g_ap = nfw_projected_f_and_g(x_ap)
        f_ap_v = float(f_ap)
        g_ap_v = float(g_ap)
        gam_nfw = float((x_ap * x_ap * f_ap_v) / g_ap_v)

        n_bg_ds = b["n_bg_ds"]
        n_tot_2d = np.maximum(b["n_bar"].reshape(n_rings, n_dsb) + n_bg_ds[None, :], 0.0)
        bg_mid = 0.5 * (n_bg_ds[1] + n_bg_ds[2])
        bg_grid = np.where(pmem_ds <= 1.10, n_bg_ds[0], bg_mid)

        r_mid = 0.5 * (b["r_lo"] + b["r_hi"])
        f_rings, _ = nfw_projected_f_and_g(r_mid[:n_in] / rs_nfw)
        u_rings = f_rings / (2.0 * math.pi * (rs_nfw ** 2) * g_ap_v)
        _, g_in = nfw_projected_f_and_g(b["r_in_med"] / rs_nfw)
        u_in = (float(g_in) / g_ap_v) / max(math.pi * (b["r_in_med"] ** 2), 1e-6)

        p_rings = (lob_m * u_rings[:, None] * g_ds_n[None, :]) / np.maximum(
            lob_m * u_rings[:, None] * g_ds_n[None, :] + bg_grid[None, :], 1e-12
        )
        n_rings_s = np.where(
            pmem_ds[None, :] <= 1.10,
            n_tot_2d[:n_in, 0:1],
            0.5 * (n_tot_2d[:n_in, 1:2] + n_tot_2d[:n_in, 2:3]),
        )
        sum_p1mp_rings = float(
            np.sum(b["area_med"][:n_in, None] * n_rings_s * p_rings * (1.0 - p_rings) * pmem_dw[None, :])
        )

        p_in = (lob_m * u_in * g_ds_n) / np.maximum(lob_m * u_in * g_ds_n + bg_grid, 1e-12)
        n_in_s = max(float(b["n_in02_mean"]), 0.0) * g_ds_n + bg_grid * math.pi * (b["r_in_med"] ** 2)
        sum_p1mp_in = float(np.sum(n_in_s * p_in * (1.0 - p_in) * pmem_dw))
        term1 = (1.0 - 0.2 * gam_nfw) * (sum_p1mp_in + sum_p1mp_rings) / max(lob_m, 1.0)

        u_edge = f_ap_v / (2.0 * math.pi * (rs_nfw ** 2) * g_ap_v)
        p_edge = (lob_m * u_edge * g_ds_n) / np.maximum(lob_m * u_edge * g_ds_n + bg_grid, 1e-12)
        x4, x5 = float(b["x_mid"][n_in - 1]), float(b["x_mid"][n_in])
        w5 = (0.0 - math.log(x4)) / max(math.log(x5) - math.log(x4), 1e-6)
        n_edge_4 = (1.0 - w5) * n_tot_2d[n_in - 1] + w5 * n_tot_2d[n_in]
        n_edge_s = np.where(pmem_ds <= 1.10, n_edge_4[0], 0.5 * (n_edge_4[1] + n_edge_4[2]))
        term2 = (0.2 / max(lob_m, 1.0)) * (2.0 * math.pi * (rlam ** 2)) * float(
            np.sum(n_edge_s * p_edge * pmem_dw)
        )

        eta_val = float(np.clip(term1 + term2, 0.02, eta_max))
        lob_list.append(lob_m)
        eta_list.append(eta_val)
        tab.append(
            {
                "llo": float(b["llo"]),
                "lhi": float(b["lhi"]),
                "lob_mean": lob_m,
                "gamma_nfw": gam_nfw,
                "term1": float(term1),
                "term2": float(term2),
                "eta_R": eta_val,
            }
        )

    order = np.argsort(lob_list)
    lx = np.log(np.asarray(lob_list, dtype=np.float64)[order])
    ey = np.asarray(eta_list, dtype=np.float64)[order]
    spl = PchipInterpolator(lx, ey, extrapolate=False)
    x_min, x_max = float(lx[0]), float(lx[-1])
    y_min, y_max = float(ey[0]), float(ey[-1])

    def eta_R_fn(lob_val: FloatArray | float) -> FloatArray:
        lv = np.log(np.maximum(np.asarray(lob_val, dtype=np.float64), 0.5))
        lvc = np.clip(lv, x_min, x_max)
        out = np.asarray(spl(lvc), dtype=np.float64)
        out = np.where(lv < x_min, y_min, np.where(lv > x_max, y_max, out))
        return np.clip(out, 0.02, eta_max)

    return eta_R_fn, tab


def outer_percolation_window(
    x_mid: FloatArray,
    lam_ob_mean: float,
    p_perc: float,
    perc: PercolationParams,
) -> FloatArray:
    """Outer-only Gaussian percolation exclusion dip w_perc(x) (= 1 strictly for x <= 1)."""
    xm = np.asarray(x_mid, dtype=np.float64)
    amp = float(p_perc) * ((perc.w_perc_lambda_pivot / max(float(lam_ob_mean), 8.0)) ** perc.w_perc_power_index)
    dip = np.clip(amp, 0.0, perc.w_perc_max) * np.exp(-0.5 * ((xm - perc.w_perc_x0) / perc.w_perc_sigma) ** 2)
    return np.where(xm > 1.0, 1.0 - dip, 1.0)


def compute_pmem_invariant_kernels(
    b: dict[str, Any],
    p_perc: float,
    params: SelectionModelParams,
    *,
    n_rings: int = 11,
    n_color_bands: int = 4,
) -> tuple[FloatArray, FloatArray]:
    """Exact p_mem-invariant 2-halo linear-response kernels ``(K_aper, K_lss)`` on 44 cells.

    Symmetrizes only the Blue-mid and Red-mid wings of ``c0_rnd_ab_det`` to remove
    empty-random foreground blue tilt while preserving Core and Far-wing amplitudes.
    """
    n_cells = n_rings * n_color_bands
    w_perc = outer_percolation_window(b["x_mid"], b["lob_mean"], p_perc, params.percolation)
    w_perc_cell = np.repeat(w_perc, n_color_bands)
    lam_rnd = max(float(b["lam_rnd"]), 0.10)
    f_env = float(b["f_env_clust"])
    c0_shot = b["c0_rnd_tot"] - b["c0_rnd_ab"]
    c0_clust_2d = b["c0_rnd_ab_det"].reshape(n_rings, n_color_bands).copy()
    mid_sym = 0.5 * (c0_clust_2d[:, 1] + c0_clust_2d[:, 2])
    c0_clust_2d[:, 1] = mid_sym
    c0_clust_2d[:, 2] = mid_sym
    K_aper = (c0_shot / lam_rnd) * w_perc_cell
    K_lss = (f_env * c0_clust_2d.reshape(n_cells) / lam_rnd) * w_perc_cell
    return K_aper, K_lss
