"""Truncated 3D Einasto + CLensPy mis-centering + 2-halo baseline + Schur covariance.

Strictly blind: operates exclusively on ``FullSkyRichnessStack`` optical observables.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from clenspy.selection.miscentering_kernel import _clustered_nodes
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
    njit: Any = _numba_njit
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def _fallback_njit(*args: Any, **kwargs: Any) -> Any:
        def _wrap(fn: Any) -> Any:
            return fn

        return _wrap

    njit = _fallback_njit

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
_GL_L_U = np.ascontiguousarray(0.5 * (_GL_L_NODES + 1.0), dtype=np.float64)
_GL_L_WU = np.ascontiguousarray(0.5 * _GL_L_WTS, dtype=np.float64)
_GL_L_U2 = np.ascontiguousarray(_GL_L_U * _GL_L_U, dtype=np.float64)
_GL_L_2UWU = np.ascontiguousarray(2.0 * _GL_L_U * _GL_L_WU, dtype=np.float64)
_GL_R_NODES_RAW, _GL_R_WTS_RAW = leggauss(6)
_GL_R_NODES = np.ascontiguousarray(_GL_R_NODES_RAW, dtype=np.float64)
_GL_R_WTS = np.ascontiguousarray(_GL_R_WTS_RAW, dtype=np.float64)
_AZ_T14, _AZ_W14 = _clustered_nodes(14)
_AZ_SIN2_14 = np.ascontiguousarray(np.sin(0.5 * _AZ_T14) ** 2, dtype=np.float64)
_AZ_W_OVER_PI_14 = np.ascontiguousarray(_AZ_W14 / math.pi, dtype=np.float64)
_LAG_CACHE: dict[int, tuple[FloatArray, FloatArray]] = {}
_EINASTO_BATCH_CACHE: dict[tuple[Any, ...], tuple[FloatArray, FloatArray, FloatArray, FloatArray]] = {}


def _laguerre_gamma2_nodes(order: int) -> tuple[FloatArray, FloatArray]:
    cached = _LAG_CACHE.get(order)
    if cached is None:
        t_nodes, w_raw = laggauss(order)
        wts = w_raw * t_nodes
        wts /= np.sum(wts)
        cached = (
            np.ascontiguousarray(t_nodes, dtype=np.float64),
            np.ascontiguousarray(wts, dtype=np.float64),
        )
        _LAG_CACHE[order] = cached
    return cached


@njit(cache=True, inline="always")
def _einasto_proj_scalar_numba(
    R: float,
    r_s: float,
    r_t: float,
    alpha_e: float,
    inv_alpha2: float,
    r_t2: float,
    gl_l_u2: FloatArray,
    gl_l_2uwu: FloatArray,
) -> float:
    if R >= r_t:
        return 0.0
    r2 = R * R
    diff = r_t2 - r2
    l_max = math.sqrt(diff) if diff > 0.0 else 0.0
    acc = 0.0
    inv_rs = 1.0 / r_s
    for q in range(gl_l_u2.shape[0]):
        l_val = l_max * gl_l_u2[q]
        r3 = math.sqrt(r2 + l_val * l_val)
        if r3 < 1e-4:
            r3 = 1e-4
        rho = math.exp(-inv_alpha2 * ((r3 * inv_rs) ** alpha_e - 1.0))
        acc += rho * gl_l_2uwu[q]
    return 2.0 * l_max * acc


@njit(cache=True)
def _einasto_aperture_batch_numba(
    r_lo_all: FloatArray,
    r_hi_all: FloatArray,
    n_science_rings: int,
    r_s_arr: FloatArray,
    r_t_arr: FloatArray,
    alpha_e: float,
    f_mis: float,
    sigma_mis: float,
    lag_t: FloatArray,
    lag_w: FloatArray,
    gl_l_u2: FloatArray,
    gl_l_2uwu: FloatArray,
    gl_r_nodes: FloatArray,
    gl_r_wts: FloatArray,
    az_sin2: FloatArray,
    az_w_over_pi: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    n_k = r_s_arr.shape[0]
    n_tot = r_lo_all.shape[0]
    n_ap = n_tot - n_science_rings
    sig_mix_out = np.empty((n_k, n_science_rings), dtype=np.float64)
    sig_cen_out = np.empty((n_k, n_science_rings), dtype=np.float64)
    sig_mis_out = np.empty((n_k, n_science_rings), dtype=np.float64)
    frac_in_out = np.empty(n_k, dtype=np.float64)

    inv_alpha2 = 2.0 / alpha_e
    do_mis = (f_mis > 1e-5) and (sigma_mis > 1e-4)
    one_m_fmis = 1.0 - f_mis
    n_lag = lag_t.shape[0]
    n_az = az_sin2.shape[0]
    n_gl_r = gl_r_nodes.shape[0]
    n_gl_l = gl_l_u2.shape[0]

    for j in range(n_k):
        r_s = r_s_arr[j]
        r_t = r_t_arr[j]
        r_t2 = r_t * r_t
        inv_rs = 1.0 / r_s

        # 3D normalization integral
        norm_acc = 0.0
        for q in range(n_gl_l):
            r_val = r_t * gl_l_u2[q]
            r_cl = r_val if r_val > 1e-4 else 1e-4
            rho = math.exp(-inv_alpha2 * ((r_cl * inv_rs) ** alpha_e - 1.0))
            norm_acc += (r_val * r_val) * rho * r_t * gl_l_2uwu[q]
        norm3d = 4.0 * math.pi * norm_acc
        if norm3d < 1e-30:
            norm3d = 1e-30
        inv_norm3d = 1.0 / norm3d

        int_in = 0.0
        int_ap = 0.0

        for k in range(n_tot):
            r0 = r_lo_all[k]
            r1 = r_hi_all[k]
            r1_eff = r1 if r1 < r_t else r_t
            s_cen = 0.0
            if r1_eff > r0:
                dr2 = r1 * r1 - r0 * r0
                if dr2 < 1e-12:
                    dr2 = 1e-12
                half_sum = 0.5 * (r1_eff + r0)
                half_diff = 0.5 * (r1_eff - r0)
                inv_dr2 = 1.0 / dr2
                c_acc = 0.0
                for qr in range(n_gl_r):
                    rm = half_sum + half_diff * gl_r_nodes[qr]
                    wm = half_diff * gl_r_wts[qr] * 2.0 * rm * inv_dr2
                    c_acc += wm * _einasto_proj_scalar_numba(
                        rm, r_s, r_t, alpha_e, inv_alpha2, r_t2, gl_l_u2, gl_l_2uwu
                    )
                s_cen = c_acc * inv_norm3d

            if not do_mis:
                s_mis = s_cen
                s_mix = s_cen
            else:
                prod_r = r0 * r1
                r_mid = math.sqrt(prod_r) if prod_r > 1e-12 else 1e-6
                rx = r_mid * inv_rs
                m_acc = 0.0
                for il in range(n_lag):
                    r_mis_x = (lag_t[il] * sigma_mis) * inv_rs
                    if r_mis_x == 0.0:
                        s_az = (
                            _einasto_proj_scalar_numba(
                                rx * r_s, r_s, r_t, alpha_e, inv_alpha2, r_t2, gl_l_u2, gl_l_2uwu
                            )
                            * inv_norm3d
                        )
                    else:
                        d_x = rx - r_mis_x
                        d_x2 = d_x * d_x
                        four_rr = 4.0 * rx * r_mis_x
                        az_acc = 0.0
                        for ia in range(n_az):
                            ux = math.sqrt(d_x2 + four_rr * az_sin2[ia])
                            az_acc += az_w_over_pi[ia] * _einasto_proj_scalar_numba(
                                ux * r_s, r_s, r_t, alpha_e, inv_alpha2, r_t2, gl_l_u2, gl_l_2uwu
                            )
                        s_az = az_acc * inv_norm3d
                    m_acc += lag_w[il] * s_az
                s_mis = m_acc
                s_mix = one_m_fmis * s_cen + f_mis * s_mis

            if k < n_science_rings:
                sig_mix_out[j, k] = s_mix
                sig_cen_out[j, k] = s_cen
                sig_mis_out[j, k] = s_mis
            else:
                ap_idx = k - n_science_rings
                mass_k = s_mix * math.pi * (r1 * r1 - r0 * r0)
                int_ap += mass_k
                if ap_idx < 4:
                    int_in += mass_k

        if n_ap > 0:
            ap_norm = int_ap if int_ap > 1e-12 else 1e-12
            inv_ap = 1.0 / ap_norm
            for k in range(n_science_rings):
                sig_mix_out[j, k] *= inv_ap
                sig_cen_out[j, k] *= inv_ap
                sig_mis_out[j, k] *= inv_ap
            frac_in_out[j] = int_in * inv_ap
        else:
            frac_in_out[j] = 0.0

    return sig_mix_out, sig_cen_out, sig_mis_out, frac_in_out


def _einasto_aperture_batch_numpy(
    r_lo_all: FloatArray,
    r_hi_all: FloatArray,
    n_science_rings: int,
    r_s_arr: FloatArray,
    r_t_arr: FloatArray,
    alpha_e: float,
    f_mis: float,
    sigma_mis: float,
    lag_t: FloatArray,
    lag_w: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Pure-NumPy vectorized fallback matching ``_einasto_aperture_batch_numba``."""
    n_k = len(r_s_arr)
    n_tot = len(r_lo_all)
    n_ap = n_tot - n_science_rings
    sig_mix_out = np.zeros((n_k, n_science_rings), dtype=np.float64)
    sig_cen_out = np.zeros((n_k, n_science_rings), dtype=np.float64)
    sig_mis_out = np.zeros((n_k, n_science_rings), dtype=np.float64)
    frac_in_out = np.zeros(n_k, dtype=np.float64)

    do_mis = (f_mis > 1e-5) and (sigma_mis > 1e-4)
    r_mid_all = np.sqrt(np.maximum(r_lo_all * r_hi_all, 1e-12))

    for j in range(n_k):
        r_s = float(r_s_arr[j])
        r_t = float(r_t_arr[j])
        norm3d = max(einasto_3d_norm(r_s, r_t, alpha_e), 1e-30)

        r1_eff = np.minimum(r_hi_all, r_t)
        valid = r1_eff > r_lo_all
        sig_cen = np.zeros(n_tot, dtype=np.float64)
        if np.any(valid):
            r0_v = r_lo_all[valid]
            r1_v = r_hi_all[valid]
            r1e_v = r1_eff[valid]
            rm = 0.5 * (r1e_v + r0_v)[:, None] + 0.5 * (r1e_v - r0_v)[:, None] * _GL_R_NODES[None, :]
            wm = (
                0.5
                * (r1e_v - r0_v)[:, None]
                * _GL_R_WTS[None, :]
                * 2.0
                * rm
                / np.maximum(r1_v ** 2 - r0_v ** 2, 1e-12)[:, None]
            )
            proj = einasto_proj_point(rm.ravel(), r_s, r_t, alpha_e).reshape(rm.shape)
            sig_cen[valid] = np.sum(wm * proj, axis=1) / norm3d

        if not do_mis:
            sig_mis = sig_cen
            sig_mix = sig_cen
        else:
            rx = r_mid_all / r_s
            r_mis_x = (lag_t * sigma_mis) / r_s
            ux = np.sqrt(
                (rx[:, None, None] - r_mis_x[None, :, None]) ** 2
                + 4.0 * rx[:, None, None] * r_mis_x[None, :, None] * _AZ_SIN2_14[None, None, :]
            )
            proj_mis = einasto_proj_point((ux * r_s).ravel(), r_s, r_t, alpha_e).reshape(ux.shape) / norm3d
            sig_mis = np.sum(lag_w[None, :] * np.sum(proj_mis * _AZ_W_OVER_PI_14[None, None, :], axis=2), axis=1)
            sig_mix = (1.0 - f_mis) * sig_cen + f_mis * sig_mis

        if n_ap > 0:
            mass_all = sig_mix[n_science_rings:] * math.pi * (
                r_hi_all[n_science_rings:] ** 2 - r_lo_all[n_science_rings:] ** 2
            )
            int_in = float(np.sum(mass_all[:4]))
            int_ap = max(float(np.sum(mass_all)), 1e-12)
            sig_mix_out[j] = sig_mix[:n_science_rings] / int_ap
            sig_cen_out[j] = sig_cen[:n_science_rings] / int_ap
            sig_mis_out[j] = sig_mis[:n_science_rings] / int_ap
            frac_in_out[j] = int_in / int_ap
        else:
            sig_mix_out[j] = sig_mix[:n_science_rings]
            sig_cen_out[j] = sig_cen[:n_science_rings]
            sig_mis_out[j] = sig_mis[:n_science_rings]

    return sig_mix_out, sig_cen_out, sig_mis_out, frac_in_out


def einasto_aperture_normalized_profile_batch(
    r_lo: FloatArray,
    r_hi: FloatArray,
    R_lam_hiMpc: float,
    r_in_hiMpc: float,
    r_s_arr: FloatArray,
    r_t_arr: FloatArray,
    alpha_e: float,
    f_mis: float,
    sigma_mis: float,
    *,
    laguerre_order: int = 4,
    use_numba: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Batched mis-centered truncated Einasto profile normalized to unit integral inside R <= R_lambda."""
    r_lo_c = np.ascontiguousarray(r_lo, dtype=np.float64)
    r_hi_c = np.ascontiguousarray(r_hi, dtype=np.float64)
    r_s_c = np.ascontiguousarray(r_s_arr, dtype=np.float64)
    r_t_c = np.ascontiguousarray(r_t_arr, dtype=np.float64)
    key = (
        r_lo_c.tobytes(),
        r_hi_c.tobytes(),
        float(R_lam_hiMpc),
        float(r_in_hiMpc),
        r_s_c.tobytes(),
        r_t_c.tobytes(),
        float(alpha_e),
        float(f_mis),
        float(sigma_mis),
        int(laguerre_order),
        bool(use_numba and _HAS_NUMBA),
    )
    cached = _EINASTO_BATCH_CACHE.get(key)
    if cached is not None:
        return cached

    r_split = min(float(r_in_hiMpc), float(R_lam_hiMpc) * 0.95)
    r_in_e = np.linspace(1e-3, r_split, 5)
    r_out_e = np.linspace(r_split, float(R_lam_hiMpc), 7)
    r_all_e = np.concatenate([r_in_e[:-1], r_out_e])
    r_lo_all = np.ascontiguousarray(np.concatenate([r_lo_c, r_all_e[:-1]]), dtype=np.float64)
    r_hi_all = np.ascontiguousarray(np.concatenate([r_hi_c, r_all_e[1:]]), dtype=np.float64)
    lag_t, lag_w = _laguerre_gamma2_nodes(laguerre_order)

    if use_numba and _HAS_NUMBA:
        res = _einasto_aperture_batch_numba(
            r_lo_all,
            r_hi_all,
            len(r_lo_c),
            r_s_c,
            r_t_c,
            float(alpha_e),
            float(f_mis),
            float(sigma_mis),
            lag_t,
            lag_w,
            _GL_L_U2,
            _GL_L_2UWU,
            _GL_R_NODES,
            _GL_R_WTS,
            _AZ_SIN2_14,
            _AZ_W_OVER_PI_14,
        )
    else:
        res = _einasto_aperture_batch_numpy(
            r_lo_all,
            r_hi_all,
            len(r_lo_c),
            r_s_c,
            r_t_c,
            float(alpha_e),
            float(f_mis),
            float(sigma_mis),
            lag_t,
            lag_w,
        )
    if len(_EINASTO_BATCH_CACHE) > 512:
        _EINASTO_BATCH_CACHE.clear()
    _EINASTO_BATCH_CACHE[key] = res
    return res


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
    r_lo_c = np.ascontiguousarray(r_lo, dtype=np.float64)
    r_hi_c = np.ascontiguousarray(r_hi, dtype=np.float64)
    r_s_a = np.array([float(r_s)], dtype=np.float64)
    r_t_a = np.array([float(r_t)], dtype=np.float64)
    lag_t, lag_w = _laguerre_gamma2_nodes(laguerre_order)
    if _HAS_NUMBA:
        sig_mix, sig_cen, sig_mis, _ = _einasto_aperture_batch_numba(
            r_lo_c,
            r_hi_c,
            len(r_lo_c),
            r_s_a,
            r_t_a,
            float(alpha_e),
            float(f_mis),
            float(sigma_mis),
            lag_t,
            lag_w,
            _GL_L_U2,
            _GL_L_2UWU,
            _GL_R_NODES,
            _GL_R_WTS,
            _AZ_SIN2_14,
            _AZ_W_OVER_PI_14,
        )
    else:
        sig_mix, sig_cen, sig_mis, _ = _einasto_aperture_batch_numpy(
            r_lo_c,
            r_hi_c,
            len(r_lo_c),
            r_s_a,
            r_t_a,
            float(alpha_e),
            float(f_mis),
            float(sigma_mis),
            lag_t,
            lag_w,
        )
    return sig_mix[0], sig_cen[0], sig_mis[0]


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
    sig_mix, sig_cen, sig_mis, frac_in = einasto_aperture_normalized_profile_batch(
        r_lo,
        r_hi,
        R_lam_hiMpc,
        r_in_hiMpc,
        np.array([float(r_s)], dtype=np.float64),
        np.array([float(r_t)], dtype=np.float64),
        alpha_e,
        f_mis,
        sigma_mis,
        laguerre_order=laguerre_order,
    )
    return sig_mix[0], sig_cen[0], sig_mis[0], float(frac_in[0])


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
def eval_radial_profile_batch(
    b: dict[str, Any],
    lam_1h_vals: FloatArray,
    prof_p: dict[str, float],
    bh_spline: CubicSpline,
    params: SelectionModelParams,
    *,
    n_rings: int = 11,
    n_aperture_annuli: int = 5,
    n_color_bands: int = 4,
    Delta_s_widths: FloatArray | None = None,
    use_rho_scaling: bool = True,
    compute_cov: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """Batched 1-halo + 2-halo radial richness profile and optional Schur covariance across ``lam_1h_vals``."""
    ds_widths = (
        np.array([2.20, 1.65, 1.65, 6.06], dtype=np.float64)
        if Delta_s_widths is None
        else np.asarray(Delta_s_widths, dtype=np.float64)
    )
    n_cell = n_rings * n_color_bands
    cov_p = params.covariance
    bounds = params.domain_bounds

    lam_1h_raw = np.atleast_1d(np.asarray(lam_1h_vals, dtype=np.float64))
    n_k = len(lam_1h_raw)
    l1 = np.maximum(lam_1h_raw, 1.0)
    bh_rel = np.maximum(np.asarray(bh_spline(np.log(l1)), dtype=np.float64), 0.25)
    a2h = prof_p["A2h_20"] * bh_rel

    r_s_arr = prof_p["r_s_lambda20_hiMpc"] * ((l1 / 20.0) ** prof_p["beta_r_s"])
    r_t_arr = prof_p["r_t_lambda20_hiMpc"] * ((l1 / 20.0) ** (1.0 / 3.0))
    alpha_e = float(prof_p["alpha_einasto"])
    f_mis = float(prof_p["f_mis"])
    sigma_mis = float(prof_p["tau_mis"]) * float(b["rlam_med"])

    # Hoisted lam_1h-invariant quantities
    probs_all, pi_1h_band = color_1h_bands_from_logits(
        prof_p["logit_f_blue_mid"],
        prof_p["logit_f_red_mid"],
        prof_p["logit_f_far_wing"],
        ds_widths,
    )
    f_rs_1h = float(np.sum(probs_all[:3]))

    sig_1h_r, sig_cen_r, sig_mis_r, frac_in_disc = einasto_aperture_normalized_profile_batch(
        b["r_lo"],
        b["r_hi"],
        b["rlam_med"],
        b["r_in_med"],
        r_s_arr,
        r_t_arr,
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
    g_ds_dw = g_ds_n * pmem_dw
    n_bg_ds = b["n_bg_ds"]
    bg_mid = 0.5 * (n_bg_ds[1] + n_bg_ds[2])
    bg_grid = np.where(pmem_ds <= 1.10, n_bg_ds[0], bg_mid)

    r_in_med = float(b["r_in_med"])
    area_med = b["area_med"]
    sig_in_eff = 2.0 * frac_in_disc / max(math.pi * r_in_med ** 2, 1e-6)
    sig_in_all = np.concatenate([sig_in_eff[:, None], sig_1h_r[:, :n_aperture_annuli]], axis=1)
    mass_in_all = np.maximum(
        np.concatenate(
            [frac_in_disc[:, None], sig_1h_r[:, :n_aperture_annuli] * area_med[None, :n_aperture_annuli]],
            axis=1,
        ),
        0.0,
    )
    u_3d = float(b["lob_mean"]) * sig_in_all[:, :, None] * g_ds_n[None, None, :]
    p_3d = u_3d / np.maximum(u_3d + bg_grid[None, None, :], 1e-12)
    wt_3d = mass_in_all[:, :, None] * g_ds_dw[None, None, :]
    f_pmem_sat = np.sum(wt_3d * p_3d, axis=(1, 2)) / np.maximum(np.sum(wt_3d, axis=(1, 2)), 1e-12)
    n_sat_ap = np.maximum(l1 - 1.0, 0.2) / np.maximum(f_pmem_sat, bounds.f_pmem_sat_min)

    sm = max(sigma_mis, 1e-3)
    t_in = r_in_med / sm
    bcg_in_disc = (1.0 - f_mis) + f_mis * (1.0 - (1.0 + t_in) * math.exp(-t_in))
    t_hi = b["r_hi"] / sm
    t_lo = b["r_lo"] / sm
    bcg_ring_prob = np.maximum(
        (1.0 - (1.0 + t_hi) * np.exp(-t_hi)) - (1.0 - (1.0 + t_lo) * np.exp(-t_lo)),
        0.0,
    )
    bcg_ring_sig = bcg_ring_prob / np.maximum(area_med, 1e-6)
    pi_bcg = np.array([1.0 / float(ds_widths[0]), 0.0, 0.0, 0.0], dtype=np.float64)
    bcg_term_cell = (bcg_ring_sig[:, None] * pi_bcg[None, :]).reshape(n_cell)

    n_1h_cen = (n_sat_ap[:, None, None] * sig_cen_r[:, :, None] * pi_1h_band[None, None, :]).reshape(n_k, n_cell)
    n_1h_mis = (
        (n_sat_ap[:, None, None] * sig_mis_r[:, :, None] * pi_1h_band[None, None, :]).reshape(n_k, n_cell)
        + bcg_term_cell[None, :]
    )
    n_1h = (1.0 - f_mis) * n_1h_cen + f_mis * n_1h_mis

    w_perc = outer_percolation_window(b["x_mid"], b["lob_mean"], prof_p["p_perc"], params.percolation)
    lss_unit_r = b["wp_mid"] * w_perc
    lss_unit_cell = (lss_unit_r[:, None] * b["pi_base"][None, :]).reshape(n_cell)
    lss_unit_in = float(
        np.sum(lss_unit_cell.reshape(n_rings, n_color_bands)[0, :3] * ds_widths[:3])
    ) * (math.pi * r_in_med ** 2)
    n_lss_base = a2h[:, None] * lss_unit_cell[None, :]
    n_lss_in = a2h * lss_unit_in

    scale_1h = np.where(lam_1h_raw < 1.0, np.maximum(lam_1h_raw, 0.0), 1.0)
    base_tot = n_lss_base + scale_1h[:, None] * n_1h
    in02_base = bcg_in_disc + n_sat_ap * frac_in_disc * f_rs_1h + n_lss_in

    cell_vol_2d = (area_med[:, None] * ds_widths[None, :]).reshape(n_rings, n_color_bands)
    cell_vol = cell_vol_2d.reshape(n_cell)

    c0_diff = b["c0_rnd_tot"] - b["c0_rnd_ab"]
    c0_host = c0_diff + b["f_env"] * b["c0_rnd_ab"]
    var_l2_host = max(b["var_rnd_tot"] - b["var_rnd_ab"], 1e-6) + b["f_env"] * max(b["var_rnd_ab"], 0.0)
    sel_core_r = np.maximum((c0_host / max(var_l2_host, 0.25)).reshape(n_rings, n_color_bands)[:, 0], 0.0) * w_perc
    sel_sep = (sel_core_r[:, None] * b["pi_base"][None, :]).reshape(n_cell)
    raw_in_int = float(
        np.sum(sel_sep.reshape(n_rings, n_color_bands)[:n_aperture_annuli, :3] * cell_vol_2d[:n_aperture_annuli, :3])
    )
    f_disc_in = min((r_in_med / max(float(b["rlam_med"]), 0.3)) ** 2, 0.5)
    sel_unit = sel_sep / max(raw_in_int, 1e-6)
    sel_unit_k = np.broadcast_to(sel_unit[None, :], (n_k, n_cell)).copy()

    if not compute_cov:
        empty_cov = np.empty((0, 0, 0), dtype=np.float64)
        return base_tot, empty_cov, empty_cov, empty_cov, sel_unit_k, in02_base, f_disc_in

    c_diff = np.maximum(b["C_rnd_tot"] - b["C_rnd_ab"], 0.0)
    c_diff = 0.5 * (c_diff + c_diff.T)
    f_env = float(b["f_env_clust"])
    c_ab_det = b["C_rnd_ab_det"]
    c0_ab_det = b["c0_rnd_ab_det"]
    var_diff = max(float(b["var_rnd_tot"] - b["var_rnd_ab"]), 1e-6)
    var_ab_det = max(float(b["var_rnd_ab_det"]), 0.0)
    inv_cell_vol = 1.0 / np.maximum(cell_vol, 1e-6)
    mis_prefac = f_mis * (1.0 - f_mis) + cov_p.cov_miscentering_extra_frac * f_mis
    sig_shape_sq = float(prof_p["sigma_profile_shape"]) ** 2

    c1_k = np.empty((n_k, n_cell, n_cell), dtype=np.float64)
    c2h_k = np.empty((n_k, n_cell, n_cell), dtype=np.float64)
    ctot_k = np.empty((n_k, n_cell, n_cell), dtype=np.float64)

    for j in range(n_k):
        n1_j = n_1h[j]
        dn_mis = n_1h_mis[j] - n_1h_cen[j]
        cov_mis = mis_prefac * np.outer(dn_mis, dn_mis)
        cov_pois = np.diag(np.maximum(n1_j, 0.0) * inv_cell_vol + sig_shape_sq * (n1_j ** 2))
        c1 = 0.5 * ((cov_pois + cov_mis) + (cov_pois + cov_mis).T)

        rho_scale = 1.0
        if use_rho_scaling:
            rho_2h = float(np.clip((float(b["lob_mean"]) - float(l1[j])) / max(float(b["lam_rnd"]), 0.3), 0.4, 3.0))
            rho_scale = rho_2h ** cov_p.cov_offdiag_scale

        env_sc = f_env * rho_scale
        c_2h = c_diff + np.diag(np.maximum(n_lss_base[j], 0.0) * inv_cell_vol) + env_sc * c_ab_det
        c_2h = 0.5 * (c_2h + c_2h.T)

        c0 = c0_diff + env_sc * c0_ab_det
        var_l2 = max(var_diff + env_sc * var_ab_det, 0.25)

        ev, vec = np.linalg.eigh(c_2h)
        ev_max = max(float(ev.max()), 1.0)
        ev_min_raw = max(float(ev.min()), 1e-6 * ev_max)
        ev_clip = np.maximum(ev, 1e-6 * ev_max)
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

        c1_k[j] = c1
        c2h_k[j] = c_2h_schur
        ctot_k[j] = 0.5 * ((c1 + c_2h_schur) + (c1 + c_2h_schur).T)

    return base_tot, c1_k, c2h_k, ctot_k, sel_unit_k, in02_base, f_disc_in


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
    compute_cov: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
    """Evaluate 1-halo + 2-halo radial richness profile and optional Schur-conditioned covariance."""
    base_k, c1_k, c2h_k, ctot_k, sel_u_k, in02_k, f_disc_in = eval_radial_profile_batch(
        b,
        np.array([float(lam_1h)], dtype=np.float64),
        prof_p,
        bh_spline,
        params,
        n_rings=n_rings,
        n_aperture_annuli=n_aperture_annuli,
        n_color_bands=n_color_bands,
        Delta_s_widths=Delta_s_widths,
        use_rho_scaling=use_rho_scaling,
        compute_cov=compute_cov,
    )
    if compute_cov:
        return base_k[0], c1_k[0], c2h_k[0], ctot_k[0], sel_u_k[0], float(in02_k[0]), f_disc_in
    empty = np.empty((0, 0), dtype=np.float64)
    return base_k[0], empty, empty, empty, sel_u_k[0], float(in02_k[0]), f_disc_in
