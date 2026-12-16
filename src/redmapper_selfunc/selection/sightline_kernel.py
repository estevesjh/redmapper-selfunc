"""Power-law sightline richness kernel P(lambda_2h | lambda_1h), corr_1h_2h, and Schechter phi_1h."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import log_ndtr, ndtr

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

from redmapper_selfunc.selection.percolation import percolation_survival
from redmapper_selfunc.utils.model_parameters import SelectionModelParams
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_HALF_LOG2PI = 0.5 * math.log(2.0 * math.pi)
_U24_LEG, _W24_LEG = np.polynomial.legendre.leggauss(24)
_U24_01 = 0.5 * (_U24_LEG + 1.0)
_W24_01 = 0.5 * _W24_LEG

_PERC_NORM_CACHE: dict[tuple[Any, ...], FloatArray] = {}
_KERNEL_TABLE_CACHE: dict[tuple[Any, ...], tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]] = {}


@njit(cache=True, inline="always")
def _log_ndtr_scalar(x: float) -> float:
    if x > 0.0:
        return math.log1p(-0.5 * math.erfc(x * _INV_SQRT2))
    if x >= -25.0:
        return math.log(0.5 * math.erfc(-x * _INV_SQRT2))
    inv_x2 = 1.0 / (x * x)
    poly = 1.0 + inv_x2 * (
        -1.0
        + inv_x2
        * (
            3.0
            + inv_x2
            * (-15.0 + inv_x2 * (105.0 + inv_x2 * (-945.0 + inv_x2 * (10395.0 - 135135.0 * inv_x2))))
        )
    )
    return -0.5 * x * x - _HALF_LOG2PI - math.log(-x) + math.log(poly)


@njit(cache=True)
def _solve_truncated_log_mean_numba(
    mu_a: FloatArray,
    a: FloatArray,
    s: FloatArray,
    lmin: FloatArray,
) -> FloatArray:
    n = mu_a.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        mv = mu_a[i] if mu_a[i] > 0.10 else 0.10
        av = a[i] if a[i] > 0.05 else 0.05
        sv = s[i]
        if sv < 0.08:
            sv = 0.08
        elif sv > 1.50:
            sv = 1.50
        lv = lmin[i] if lmin[i] > 0.0 else 0.0
        target = mv + av
        if target < 1e-6:
            target = 1e-6
        floor = lv + av
        if floor < 1e-6:
            floor = 1e-6
        log_t = math.log(target)
        log_a = math.log(floor)
        half_s2 = 0.5 * sv * sv
        inv_s = 1.0 / sv
        mu = log_t - half_s2
        for _ in range(3):
            z0 = (log_a - mu) * inv_s
            u1 = sv - z0
            u0 = -z0
            lp1 = _log_ndtr_scalar(u1)
            lp0 = _log_ndtr_scalar(u0)
            f_val = mu + half_s2 + lp1 - lp0 - log_t
            e1 = -0.5 * u1 * u1 - _HALF_LOG2PI - lp1
            if e1 < -50.0:
                e1 = -50.0
            elif e1 > 50.0:
                e1 = 50.0
            e0 = -0.5 * u0 * u0 - _HALF_LOG2PI - lp0
            if e0 < -50.0:
                e0 = -50.0
            elif e0 > 50.0:
                e0 = 50.0
            m1 = math.exp(e1)
            m0 = math.exp(e0)
            df = 1.0 + (m1 - m0) * inv_s
            if df < 0.05:
                df = 0.05
            elif df > 1.05:
                df = 1.05
            mu = mu - f_val / df
        out[i] = mu
    return out


def _solve_truncated_log_mean_numpy(
    mu_2h: FloatArray,
    lam_bkg_local: FloatArray,
    sig_cond: FloatArray,
    lam_min: FloatArray | float = 0.0,
) -> FloatArray:
    """Pure-NumPy reference implementation of truncated conditional log-mean inversion."""
    mu_a = np.maximum(np.asarray(mu_2h, dtype=np.float64), 0.10)
    a = np.maximum(np.asarray(lam_bkg_local, dtype=np.float64), 0.05)
    s = np.clip(np.asarray(sig_cond, dtype=np.float64), 0.08, 1.50)
    lmin = np.maximum(np.asarray(lam_min, dtype=np.float64), 0.0)
    target = np.maximum(mu_a + a, 1e-6)
    floor = np.maximum(lmin + a, 1e-6)
    log_t = np.log(target)
    log_a = np.log(floor)

    mu = log_t - 0.5 * s * s
    for _ in range(3):
        z0 = (log_a - mu) / s
        u1 = s - z0
        u0 = -z0
        lp1 = log_ndtr(u1)
        lp0 = log_ndtr(u0)
        f_val = mu + 0.5 * s * s + lp1 - lp0 - log_t
        m1 = np.exp(np.clip(-0.5 * u1 * u1 - _HALF_LOG2PI - lp1, -50.0, 50.0))
        m0 = np.exp(np.clip(-0.5 * u0 * u0 - _HALF_LOG2PI - lp0, -50.0, 50.0))
        df = np.clip(1.0 + (m1 - m0) / s, 0.05, 1.05)
        mu = mu - f_val / df
    return mu


def corr_1h_2h_to_log_rho12(
    corr_1h_2h: FloatArray | float,
    sig_y1: FloatArray | float,
    sig_y2: FloatArray | float,
) -> FloatArray:
    """Exact lognormal inversion from linear correlation corr_1h_2h to log-space rho_12."""
    r = np.clip(np.asarray(corr_1h_2h, dtype=np.float64), -0.85, 0.85)
    s1 = np.maximum(np.asarray(sig_y1, dtype=np.float64), 0.05)
    s2 = np.maximum(np.asarray(sig_y2, dtype=np.float64), 0.05)
    denom_lin = np.sqrt(np.maximum((np.exp(s1 * s1) - 1.0) * (np.exp(s2 * s2) - 1.0), 1e-12))
    arg = np.maximum(1.0 + r * denom_lin, 1e-6)
    return np.clip(np.log(arg) / (s1 * s2), -0.85, 0.85)


def solve_truncated_log_mean(
    mu_2h: FloatArray,
    lam_bkg_local: FloatArray,
    sig_cond: FloatArray,
    lam_min: FloatArray | float = 0.0,
    *,
    use_numba: bool = True,
) -> FloatArray:
    """Invert exact truncated conditional mean in 3 Newton steps from untruncated guess."""
    if not (use_numba and _HAS_NUMBA):
        return _solve_truncated_log_mean_numpy(mu_2h, lam_bkg_local, sig_cond, lam_min)
    mu_b, a_b, s_b, lmin_b = np.broadcast_arrays(
        np.asarray(mu_2h, dtype=np.float64),
        np.asarray(lam_bkg_local, dtype=np.float64),
        np.asarray(sig_cond, dtype=np.float64),
        np.asarray(lam_min, dtype=np.float64),
    )
    out_flat = _solve_truncated_log_mean_numba(
        np.ascontiguousarray(mu_b.ravel(), dtype=np.float64),
        np.ascontiguousarray(a_b.ravel(), dtype=np.float64),
        np.ascontiguousarray(s_b.ravel(), dtype=np.float64),
        np.ascontiguousarray(lmin_b.ravel(), dtype=np.float64),
    )
    return out_flat.reshape(mu_b.shape)


def truncated_detected_mean_2h(
    lam_1h: FloatArray | float,
    mu_y2: FloatArray,
    sig_y2: FloatArray,
    lam_bkg_local: FloatArray,
    *,
    lambda_1h_min: float = 0.08,
    lambda_cut_min: float = 5.0,
    lambda_ob_max: float = 400.0,
) -> FloatArray:
    """Exact analytic detected conditional mean E[lambda_2h | lambda_1h, cut <= lob <= max]."""
    l1_eval = np.maximum(np.asarray(lam_1h, dtype=np.float64), lambda_1h_min)
    a = np.maximum(np.asarray(lam_bkg_local, dtype=np.float64), 0.05)
    s = np.clip(np.asarray(sig_y2, dtype=np.float64), 0.08, 1.50)
    lmin = np.maximum(lambda_cut_min - l1_eval, 0.0)
    lhi = np.maximum(lambda_ob_max - l1_eval, lmin + 5.0)
    z0 = (np.log(np.maximum(lmin + a, 1e-6)) - mu_y2) / s
    z1 = (np.log(np.maximum(lhi + a, 1e-6)) - mu_y2) / s
    num = np.where(z0 > 2.0, ndtr(-(z0 - s)) - ndtr(-(z1 - s)), ndtr(z1 - s) - ndtr(z0 - s))
    den = np.where(z0 > 2.0, ndtr(-z0) - ndtr(-z1), ndtr(z1) - ndtr(z0))
    ratio = np.where(den > 1e-12, np.maximum(num, 1e-300) / np.maximum(den, 1e-12), 1.0)
    mean_sh = np.exp(np.clip(mu_y2 + 0.5 * s * s, -20.0, 20.0)) * ratio
    return np.maximum(mean_sh - a, lmin + 0.05)


def compute_frame_a_mu2h_and_offset(
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray],
    params: SelectionModelParams,
) -> tuple[FloatArray, FloatArray]:
    """Frame A physical mean mu_2h(lambda_1h, z) solved via 5 fixed-point iterations."""
    bounds = params.domain_bounds
    l1_eval = np.maximum(np.asarray(lam_1h, dtype=np.float64), bounds.lambda_1h_min)
    l1_a = np.maximum(l1_eval, bounds.lambda_1h_kernel_min)
    mu_lss_20 = max(float(sel_p["lambda_lss_lambda20"]), 0.05)
    beta_mu = float(sel_p["beta_mu_2h"])
    beta_local = max(float(sel_p["beta_local_env"]), bounds.beta_local_min)

    lss_part = mu_lss_20 * ((l1_a / 20.0) ** beta_mu)
    mu_2h = lam_rnd_fn(l1_eval) + lss_part
    for _ in range(5):
        mu_2h = lam_rnd_fn(l1_eval + mu_2h) + lss_part
    lam_bkg_local = np.clip(
        beta_local * lam_rnd_fn(l1_eval + mu_2h),
        bounds.lambda_rnd_local_min,
        bounds.lambda_rnd_local_max,
    )
    return mu_2h, lam_bkg_local


def host_var_frac_and_sig_y1(
    lam_1h: FloatArray,
    xi_bundle: dict[str, Any],
    params: SelectionModelParams,
) -> tuple[FloatArray, FloatArray]:
    """Fixed-aperture fractional variance and log-scatter of host richness lambda_1h."""
    rc = params.richness_correlation_1h_2h
    if params.physics_assumptions.use_two_way_corr_1h_2h:
        f_mis = float(xi_bundle.get("f_mis", 0.25))
        tau_mis = float(xi_bundle.get("tau_mis", 0.18))
        delta_mis = min(rc.delta_mis_slope * tau_mis, rc.delta_mis_max)
        var_frac_1h = (
            1.0 / np.maximum(lam_1h, 1.0)
            + (rc.sigma_intr_1h ** 2)
            + f_mis * (1.0 - f_mis) * (delta_mis ** 2)
        )
        sig_y1 = np.sqrt(np.log(1.0 + var_frac_1h))
        return var_frac_1h, sig_y1
    sig_y1 = np.sqrt(1.0 / np.maximum(lam_1h, 1.0) + rc.sigma_intr_1h_baseline ** 2)
    var_frac_1h = np.maximum(np.exp(sig_y1 * sig_y1) - 1.0, 1e-6)
    return var_frac_1h, sig_y1


def compute_frame_a_corr_1h_2h(
    lam_1h: FloatArray | float,
    mu_2h: FloatArray | float,
    xi_bundle: dict[str, Any],
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray],
    params: SelectionModelParams,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Blind Frame A correlation corr_1h_2h and dispersion D_lambda(lambda_1h, z)."""
    rc = params.richness_correlation_1h_2h
    bounds = params.domain_bounds
    l1_a = np.maximum(np.asarray(lam_1h, dtype=np.float64), 1.0)
    mu_a = np.maximum(np.asarray(mu_2h, dtype=np.float64), 0.10)
    V_l2, D_lam, eta_R = xi_bundle["predict_var_dlam"](l1_a, mu_a)
    lob_eff = l1_a + mu_a
    alpha_rnd = dln_lrnd_fn(lob_eff)
    f_cont_eff = np.clip(mu_a / np.maximum(lob_eff, 1.0), 0.02, 0.95)
    var_frac_1h, _ = host_var_frac_and_sig_y1(l1_a, xi_bundle, params)

    if params.physics_assumptions.use_two_way_corr_1h_2h:
        sig_1_sq = (l1_a ** 2) * var_frac_1h
        eta_2 = np.clip(alpha_rnd * f_cont_eff, 0.0, rc.eta_2h_frac_max * eta_R)
        eta_1 = np.maximum(eta_R - eta_2, rc.eta_1h_min)
        sig_2 = ((1.0 - eta_R) / np.maximum(1.0 - eta_1, 0.20)) * np.sqrt(np.maximum(V_l2, 1e-6))
        sig_2_sq = sig_2 * sig_2
        v_1 = ((1.0 - eta_2) ** 2) * sig_1_sq + (eta_1 ** 2) * sig_2_sq
        v_2 = (eta_2 ** 2) * sig_1_sq + ((1.0 - eta_1) ** 2) * sig_2_sq
        cov_12 = eta_2 * (1.0 - eta_2) * sig_1_sq + eta_1 * (1.0 - eta_1) * sig_2_sq
        hi_clip = bounds.corr_1h_2h_max if params.physics_assumptions.clip_two_way_corr_1h_2h else 0.999
        corr_1h_2h = np.clip(cov_12 / np.sqrt(np.maximum(v_1 * v_2, 1e-12)), 0.0, hi_clip)
    else:
        cv_1h = np.sqrt(var_frac_1h)
        dr_adap = (alpha_rnd * (1.0 - f_cont_eff) / np.maximum(1.0 - eta_R, 1.0 - bounds.eta_R_max)) * (
            mu_a * cv_1h / np.sqrt(np.maximum(V_l2, 1e-6))
        )
        corr_1h_2h = np.clip(dr_adap, 0.0, bounds.corr_1h_2h_max)
    return corr_1h_2h, D_lam, V_l2, eta_R


def schechter_phi_1h(lam_1h: FloatArray | float, sch_p: dict[str, float]) -> FloatArray:
    """Intrinsic 1-halo Schechter richness abundance phi_1h(lambda_1h) without low-end taper."""
    x = np.maximum(np.asarray(lam_1h, dtype=np.float64), 1.0) / max(float(sch_p["lambda_star"]), 5.0)
    return np.exp(float(sch_p.get("log_phi", 0.0))) * (x ** float(sch_p["alpha_schechter"])) * np.exp(-x)


def schechter_phi_1h_tapered(
    lam_1h: FloatArray | float,
    sch_p: dict[str, float],
    *,
    lambda_1h_min: float = 0.08,
) -> FloatArray:
    """Intrinsic 1-halo Schechter abundance with optional low-richness turnover lam0_low."""
    l1_a = np.maximum(np.asarray(lam_1h, dtype=np.float64), lambda_1h_min)
    x = l1_a / max(float(sch_p["lambda_star"]), 5.0)
    val = math.exp(float(sch_p.get("log_phi", 0.0))) * (x ** float(sch_p["alpha_schechter"])) * np.exp(-x)
    lam0 = float(sch_p.get("lam0_low", 0.0))
    if lam0 > 0.0:
        u = (l1_a / lam0) ** 2.0
        val = val * (u / (1.0 + u))
    return val


def eval_uncorrelated_kernel_params(
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    *,
    l1_floor: float = 1.20,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate baseline uncorrelated shifted log-normal parameters (mu_ln, sig_ln, a_2h)."""
    l1_a = np.maximum(np.asarray(lam_1h, dtype=np.float64), l1_floor)
    r20 = l1_a / 20.0
    mu_ln = float(sel_p["mu_ln20"]) + float(sel_p["beta_mu_2h"]) * np.log(r20)
    sig_ln = np.clip(float(sel_p["sigma_ln_lambda_2h_lambda20"]) * (r20 ** (-float(sel_p["gamma_sigma_2h"]))), 0.12, 1.25)
    a_2h = np.full_like(l1_a, max(float(sel_p["a20"]), 0.05))
    return mu_ln, sig_ln, a_2h


def moments_2h_uncorrelated(
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    *,
    lambda_cut_min: float = 5.0,
    lambda_ob_max: float = 400.0,
) -> tuple[FloatArray, FloatArray]:
    """Analytic conditional mean mu_2h and variance Var(lambda_2h | lambda_1h) for uncorrelated kernel."""
    l1_a = np.atleast_1d(np.asarray(lam_1h, dtype=np.float64))
    mu_ln, sig_ln, a_2h = eval_uncorrelated_kernel_params(l1_a, sel_p, l1_floor=1.0)
    l_min = np.maximum(lambda_cut_min - l1_a, 0.0)
    l_max = np.maximum(lambda_ob_max - l1_a, l_min + 1.0)
    z_min = (np.log(l_min + a_2h) - mu_ln) / sig_ln
    z_max = (np.log(l_max + a_2h) - mu_ln) / sig_ln
    z0 = np.maximum(ndtr(z_max) - ndtr(z_min), 1e-12)
    m1_s = np.exp(mu_ln + 0.5 * sig_ln ** 2) * np.maximum(ndtr(z_max - sig_ln) - ndtr(z_min - sig_ln), 0.0) / z0
    m2_s = np.exp(2.0 * mu_ln + 2.0 * sig_ln ** 2) * np.maximum(ndtr(z_max - 2.0 * sig_ln) - ndtr(z_min - 2.0 * sig_ln), 0.0) / z0
    mu_2h = np.maximum(m1_s - a_2h, 0.1)
    var_2h = np.maximum(m2_s - m1_s ** 2, 0.25)
    return mu_2h, var_2h


def _eval_sightline_kernel_exact(
    l1_eval: FloatArray,
    sel_p: dict[str, float],
    params: SelectionModelParams,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray],
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray],
    xi_bundle: dict[str, Any],
    *,
    return_det_mean: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    bounds = params.domain_bounds
    l1_a = np.maximum(l1_eval, bounds.lambda_1h_kernel_min)
    r20 = l1_a / 20.0
    mu_2h_cond, lam_bkg_local = compute_frame_a_mu2h_and_offset(l1_eval, sel_p, lam_rnd_fn, params)
    sig_ln = np.clip(
        float(sel_p["sigma_ln_lambda_2h_lambda20"]) * (r20 ** (-float(sel_p["gamma_sigma_2h"]))),
        0.12,
        1.25,
    )
    corr_12, _, _, _ = compute_frame_a_corr_1h_2h(l1_a, mu_2h_cond, xi_bundle, dln_lrnd_fn, params)
    _, sig_y1 = host_var_frac_and_sig_y1(l1_a, xi_bundle, params)
    rho_12 = corr_1h_2h_to_log_rho12(corr_12, sig_y1, sig_ln)
    sig_y2_cond = np.clip(sig_ln * np.sqrt(np.maximum(1.0 - rho_12 * rho_12, 0.20)), 0.10, 1.25)
    mu_y2_cond = solve_truncated_log_mean(mu_2h_cond, lam_bkg_local, sig_y2_cond, lam_min=0.0)
    if return_det_mean:
        mu_2h_out = truncated_detected_mean_2h(
            l1_eval,
            mu_y2_cond,
            sig_y2_cond,
            lam_bkg_local,
            lambda_1h_min=bounds.lambda_1h_min,
            lambda_cut_min=bounds.lambda_cut_min,
            lambda_ob_max=bounds.lambda_ob_max,
        )
    else:
        mu_2h_out = mu_2h_cond
    return mu_y2_cond, sig_y2_cond, lam_bkg_local, mu_2h_out


def _get_sightline_kernel_table(
    sel_p: dict[str, float],
    params: SelectionModelParams,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray],
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray],
    xi_bundle: dict[str, Any],
    *,
    return_det_mean: bool = False,
    cache_tag: str = "",
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    bounds = params.domain_bounds
    phys = params.physics_assumptions
    key: tuple[Any, ...] = (
        cache_tag,
        id(lam_rnd_fn),
        id(dln_lrnd_fn),
        id(xi_bundle),
        float(xi_bundle.get("f_mis", 0.25)),
        float(xi_bundle.get("tau_mis", 0.18)),
        bool(return_det_mean),
        bool(phys.use_two_way_corr_1h_2h),
        bool(phys.clip_two_way_corr_1h_2h),
        float(bounds.lambda_1h_min),
        float(bounds.lambda_1h_kernel_min),
        float(bounds.lambda_cut_min),
        float(bounds.lambda_ob_max),
        float(sel_p["lambda_lss_lambda20"]),
        float(sel_p["beta_mu_2h"]),
        float(sel_p["sigma_ln_lambda_2h_lambda20"]),
        float(sel_p["gamma_sigma_2h"]),
        float(sel_p["beta_local_env"]),
    )
    cached = _KERNEL_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    l1_base = np.geomspace(bounds.lambda_1h_min, bounds.lambda_ob_max, 1024, dtype=np.float64)
    breaks = np.array(
        [bounds.lambda_1h_min, 1.0, bounds.lambda_1h_kernel_min, bounds.lambda_cut_min, bounds.lambda_ob_max],
        dtype=np.float64,
    )
    breaks = breaks[(breaks >= bounds.lambda_1h_min) & (breaks <= bounds.lambda_ob_max)]
    l1_grid = np.unique(np.concatenate([l1_base, breaks]))
    log_l1_grid = np.log(l1_grid)
    mu_g, sig_g, a_g, mu2h_g = _eval_sightline_kernel_exact(
        l1_grid,
        sel_p,
        params,
        lam_rnd_fn,
        dln_lrnd_fn,
        xi_bundle,
        return_det_mean=return_det_mean,
    )
    entry = (log_l1_grid, mu_g, sig_g, a_g, mu2h_g)
    if len(_KERNEL_TABLE_CACHE) > 256:
        _KERNEL_TABLE_CACHE.clear()
    _KERNEL_TABLE_CACHE[key] = entry
    return entry


@timed
def eval_sightline_kernel_params(
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    params: SelectionModelParams,
    *,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    xi_bundle: dict[str, Any] | None = None,
    use_calibration_floor: bool = False,
    return_det_mean: bool = False,
    force_uncorrelated: bool = False,
    cache_tag: str = "",
    use_table: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Evaluate conditional sightline kernel parameters ``(mu_y2, sig_y2, a_2h, mu_2h)``."""
    bounds = params.domain_bounds
    if force_uncorrelated or not params.physics_assumptions.use_correlated_sightline_kernel:
        floor = 1.0 if use_calibration_floor else bounds.lambda_1h_kernel_min
        mu_ln, sig_ln, a_2h = eval_uncorrelated_kernel_params(lam_1h, sel_p, l1_floor=floor)
        mu_2h, _ = moments_2h_uncorrelated(
            lam_1h, sel_p, lambda_cut_min=bounds.lambda_cut_min, lambda_ob_max=bounds.lambda_ob_max
        )
        return mu_ln, sig_ln, a_2h, mu_2h

    if lam_rnd_fn is None or dln_lrnd_fn is None or xi_bundle is None:
        raise ValueError("Correlated sightline kernel requires lam_rnd_fn, dln_lrnd_fn, and xi_bundle")

    l1_eval = np.maximum(np.asarray(lam_1h, dtype=np.float64), bounds.lambda_1h_min)
    if use_table and l1_eval.size > 128:
        log_grid, mu_g, sig_g, a_g, mu2h_g = _get_sightline_kernel_table(
            sel_p,
            params,
            lam_rnd_fn,
            dln_lrnd_fn,
            xi_bundle,
            return_det_mean=return_det_mean,
            cache_tag=cache_tag,
        )
        log_l1 = np.log(np.clip(l1_eval, bounds.lambda_1h_min, bounds.lambda_ob_max))
        return (
            np.interp(log_l1, log_grid, mu_g),
            np.interp(log_l1, log_grid, sig_g),
            np.interp(log_l1, log_grid, a_g),
            np.interp(log_l1, log_grid, mu2h_g),
        )

    return _eval_sightline_kernel_exact(
        l1_eval,
        sel_p,
        params,
        lam_rnd_fn,
        dln_lrnd_fn,
        xi_bundle,
        return_det_mean=return_det_mean,
    )


def _perc_norm_lookup(
    l1_a: FloatArray,
    sel_p: dict[str, float],
    m_rnd: float,
    params: SelectionModelParams,
    *,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    xi_bundle: dict[str, Any] | None = None,
    cache_tag: str = "",
    force_uncorrelated: bool = False,
) -> FloatArray:
    bounds = params.domain_bounds
    perc = params.percolation
    k_perc = perc.percolation_steepness
    l1_grid = np.geomspace(bounds.lambda_1h_min, bounds.lambda_ob_max, 80)
    log_l1_grid = np.log(l1_grid)

    if force_uncorrelated or not params.physics_assumptions.use_correlated_sightline_kernel:
        key: tuple[Any, ...] = (
            "uncorr",
            round(float(sel_p["mu_ln20"]), 7),
            round(float(sel_p["beta_mu_2h"]), 7),
            round(float(sel_p["sigma_ln_lambda_2h_lambda20"]), 7),
            round(float(sel_p["gamma_sigma_2h"]), 7),
            round(float(sel_p["a20"]), 7),
            round(float(m_rnd), 6),
            round(float(k_perc), 5),
        )
    else:
        key = (
            "corr",
            cache_tag,
            round(float(sel_p["lambda_lss_lambda20"]), 7),
            round(float(sel_p["beta_mu_2h"]), 7),
            round(float(sel_p["sigma_ln_lambda_2h_lambda20"]), 7),
            round(float(sel_p["gamma_sigma_2h"]), 7),
            round(float(sel_p["beta_local_env"]), 7),
            round(float(m_rnd), 6),
            round(float(k_perc), 5),
        )
    vals = _PERC_NORM_CACHE.get(key)
    if vals is None:
        mu_g, sig_g, a_g, _ = eval_sightline_kernel_params(
            l1_grid,
            sel_p,
            params,
            lam_rnd_fn=lam_rnd_fn,
            dln_lrnd_fn=dln_lrnd_fn,
            xi_bundle=xi_bundle,
            force_uncorrelated=force_uncorrelated,
        )
        l_sc = np.maximum(np.exp(mu_g) - a_g, 2.0)
        den_map = np.maximum(1.0 - _U24_01, 1e-4)
        t_g = l_sc[:, None] * (_U24_01 / den_map)
        jac = l_sc[:, None] / (den_map ** 2)
        sh_g = np.maximum(t_g + a_g[:, None], 1e-12)
        un_g = np.exp(-0.5 * ((np.log(sh_g) - mu_g[:, None]) / sig_g[:, None]) ** 2) / (
            sh_g * math.sqrt(2.0 * math.pi) * sig_g[:, None]
        )
        un_g = un_g * percolation_survival(l1_grid[:, None].astype(np.float64), t_g, m_rnd, perc)
        vals = np.maximum(np.sum(un_g * jac * _W24_01, axis=1), 1e-300)
        if len(_PERC_NORM_CACHE) > 512:
            _PERC_NORM_CACHE.clear()
        _PERC_NORM_CACHE[key] = vals
    return np.exp(
        np.interp(np.log(np.clip(l1_a, bounds.lambda_1h_min, bounds.lambda_ob_max)), log_l1_grid, np.log(vals))
    )


def p_lob_given_l1h_calibration(
    lam_ob: FloatArray | float,
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    params: SelectionModelParams,
    *,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    xi_bundle: dict[str, Any] | None = None,
    cache_tag: str = "",
) -> FloatArray:
    """Conditional density P(lambda_ob | lambda_1h, z) used during stacked profile calibration."""
    bounds = params.domain_bounds
    lob_a = np.asarray(lam_ob, dtype=np.float64)
    l1_a = np.asarray(lam_1h, dtype=np.float64)
    if not params.physics_assumptions.use_correlated_sightline_kernel:
        mu_ln, sig_ln, a_2h = eval_uncorrelated_kernel_params(l1_a, sel_p, l1_floor=1.0)
        z0 = np.maximum(1.0 - ndtr((np.log(a_2h) - mu_ln) / sig_ln), 1e-300)
        l2h = lob_a - l1_a
        valid = (l2h >= 0.0) & (lob_a >= bounds.lambda_cut_min)
        sh = np.maximum(l2h + a_2h, 1e-12)
        pdf = np.exp(-0.5 * ((np.log(sh) - mu_ln) / sig_ln) ** 2) / (
            z0 * sh * math.sqrt(2.0 * math.pi) * sig_ln
        )
        return np.where(valid, np.maximum(pdf, 1e-300), 0.0)

    mu_y2, sig_y2, a_2h, _ = eval_sightline_kernel_params(
        l1_a,
        sel_p,
        params,
        lam_rnd_fn=lam_rnd_fn,
        dln_lrnd_fn=dln_lrnd_fn,
        xi_bundle=xi_bundle,
        cache_tag=cache_tag,
    )
    l2h = lob_a - l1_a
    valid = (l2h >= 0.0) & (lob_a >= bounds.lambda_cut_min)
    z0 = (np.log(np.maximum(a_2h, 1e-9)) - mu_y2) / sig_y2
    mass = np.maximum(ndtr(-z0), 1e-12)
    sh = np.maximum(l2h + a_2h, 1e-12)
    pdf = np.exp(-0.5 * ((np.log(sh) - mu_y2) / sig_y2) ** 2) / (
        sh * math.sqrt(2.0 * math.pi) * sig_y2 * mass
    )
    return np.where(valid, np.maximum(pdf, 1e-300), 0.0)


def p_lob_given_l1h_percolated(
    lam_ob: FloatArray | float,
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    m_rnd: float,
    params: SelectionModelParams,
    *,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    xi_bundle: dict[str, Any] | None = None,
    cache_tag: str = "",
    force_uncorrelated: bool = False,
) -> FloatArray:
    """Percolation-modulated conditional density P(lambda_ob | lambda_1h, z)."""
    bounds = params.domain_bounds
    lob_a = np.asarray(lam_ob, dtype=np.float64)
    l1_a = np.asarray(lam_1h, dtype=np.float64)
    mu_ln, sig_ln, a_2h, _ = eval_sightline_kernel_params(
        l1_a,
        sel_p,
        params,
        lam_rnd_fn=lam_rnd_fn,
        dln_lrnd_fn=dln_lrnd_fn,
        xi_bundle=xi_bundle,
        force_uncorrelated=force_uncorrelated,
        cache_tag=cache_tag,
    )
    norm_val = _perc_norm_lookup(
        l1_a,
        sel_p,
        m_rnd,
        params,
        lam_rnd_fn=lam_rnd_fn,
        dln_lrnd_fn=dln_lrnd_fn,
        xi_bundle=xi_bundle,
        cache_tag=cache_tag,
        force_uncorrelated=force_uncorrelated,
    )
    l2h = lob_a - l1_a
    valid = (l2h >= 0.0) & (lob_a >= bounds.lambda_cut_min)
    sh = np.maximum(l2h + a_2h, 1e-12)
    un = np.exp(-0.5 * ((np.log(sh) - mu_ln) / sig_ln) ** 2) / (
        sh * math.sqrt(2.0 * math.pi) * sig_ln
    )
    un = un * percolation_survival(l1_a, l2h, m_rnd, params.percolation)
    return np.where(valid, np.maximum(un / norm_val, 1e-300), 0.0)


def selection_function_S_lambda(
    lam_cut: float,
    lam_1h: FloatArray | float,
    sel_p: dict[str, float],
    m_rnd: float,
    params: SelectionModelParams,
    *,
    lam_rnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    dln_lrnd_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    xi_bundle: dict[str, Any] | None = None,
    force_uncorrelated: bool = False,
) -> FloatArray:
    """Total optical selection function S_lambda(>= lambda_cut | lambda_1h, z)."""
    bounds = params.domain_bounds
    l1_a = np.asarray(lam_1h, dtype=np.float64)
    mu_ln, sig_ln, a_2h, _ = eval_sightline_kernel_params(
        l1_a,
        sel_p,
        params,
        lam_rnd_fn=lam_rnd_fn,
        dln_lrnd_fn=dln_lrnd_fn,
        xi_bundle=xi_bundle,
        force_uncorrelated=force_uncorrelated,
    )
    l2_min = np.maximum(bounds.lambda_cut_min - l1_a, 0.0)
    l2_cut = np.maximum(float(lam_cut) - l1_a, l2_min)
    l_sc = np.maximum(np.exp(mu_ln) - a_2h, 2.0)
    den_map = np.maximum(1.0 - _U24_01, 1e-4)

    def _tail_int(lo_v: FloatArray) -> FloatArray:
        t_g = lo_v[..., None] + l_sc[..., None] * (_U24_01 / den_map)
        jac = l_sc[..., None] / (den_map ** 2)
        sh_g = np.maximum(t_g + a_2h[..., None], 1e-12)
        un_g = np.exp(-0.5 * ((np.log(sh_g) - mu_ln[..., None]) / sig_ln[..., None]) ** 2) / (
            sh_g * math.sqrt(2.0 * math.pi) * sig_ln[..., None]
        )
        un_g = un_g * percolation_survival(l1_a[..., None], t_g, m_rnd, params.percolation)
        return np.sum(un_g * jac * _W24_01, axis=-1)

    num = _tail_int(l2_cut)
    den = np.maximum(_tail_int(l2_min), 1e-300)
    return np.where(l1_a >= float(lam_cut), 1.0, np.clip(num / den, 0.0, 1.0))


def shifted_lognormal_fcont_pdf(f_cont: FloatArray, mu: float, sig: float, a: float) -> FloatArray:
    """Truncated shifted log-normal PDF on projected fraction f_cont in [0, 1]."""
    t = np.maximum(f_cont + a, 1e-12)
    z0 = (math.log(max(a, 1e-9)) - mu) / sig
    z1 = (math.log(1.0 + max(a, 1e-9)) - mu) / sig
    mass = max(float(ndtr(z1) - ndtr(z0)), 1e-12)
    z = (np.log(t) - mu) / sig
    return np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sig * t * mass)
