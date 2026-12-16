"""Annular Limber covariance integral I_{kk'} and blind xi_ll dispersion predictor."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d
from scipy.special import j1

from redmapper_selfunc.cosmology.background import CosmologyBundle
from redmapper_selfunc.utils.model_parameters import SelectionModelParams
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]


@timed
def annular_auto_integral(
    r_lo: FloatArray,
    r_hi: FloatArray,
    z_eff: float,
    cosmo_bundle: CosmologyBundle,
) -> FloatArray:
    """Projected 2D annular auto-auto covariance integral I_{kk'}(z) [h^-1 Mpc].

    Evaluated directly from CLensPy's nonlinear matter power spectrum ``PkGrid``.
    """
    pk_nl = cosmo_bundle.pk_nl
    h = cosmo_bundle.h
    k_h = pk_nl.k / h
    zi = int(np.clip(np.searchsorted(pk_nl.z, z_eff), 1, len(pk_nl.z) - 1))
    fz = (z_eff - pk_nl.z[zi - 1]) / (pk_nl.z[zi] - pk_nl.z[zi - 1])
    pk_h = ((1.0 - fz) * pk_nl.pk[zi - 1] + fz * pk_nl.pk[zi]) * (h ** 3)

    w_mat = np.zeros((len(r_lo), len(k_h)), dtype=np.float64)
    for i in range(len(r_lo)):
        r0, r1 = float(r_lo[i]), float(r_hi[i])
        w_mat[i] = 2.0 * (r1 * j1(k_h * r1) - r0 * j1(k_h * r0)) / np.maximum(k_h * (r1 ** 2 - r0 ** 2), 1e-30)
    dk = np.gradient(k_h)
    wt = (k_h * dk / (2.0 * math.pi)) * pk_h
    return (w_mat * wt[None, :]) @ w_mat.T


def build_blind_xi_predictor(
    ctx: dict[str, Any],
    params: SelectionModelParams,
    *,
    eta_R_fn: Callable[[FloatArray | float], FloatArray] | None = None,
    prof_p: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build blind clustering-variance and dispersion D_lambda predictor from xi_ll."""
    use_bins = [b for b in ctx["bins"] if b["lhi"] <= 60.0]
    if len(use_bins) < 4:
        use_bins = ctx["bins"][:5]

    rb_rlam = np.array([b["rlam_med"] for b in use_bins], dtype=np.float64)
    rb_lam = np.array([b["lam_rnd"] for b in use_bins], dtype=np.float64)
    rb_vtot = np.array([b["var_rnd_tot"] for b in use_bins], dtype=np.float64)
    rb_vab = np.array([b["var_rnd_ab"] for b in use_bins], dtype=np.float64)
    rb_vab_det = np.array([b["var_rnd_ab_det"] for b in use_bins], dtype=np.float64)

    rb_dshot = (rb_vtot - rb_vab) / np.maximum(rb_lam, 1e-6)
    rb_xirnd = np.maximum(rb_vab_det / np.maximum(rb_lam ** 2, 1e-6), 1e-8)
    f_dshot = interp1d(np.log(rb_rlam), rb_dshot, fill_value="extrapolate")
    f_xirnd = interp1d(np.log(rb_rlam), np.log(rb_xirnd), fill_value="extrapolate")
    f_lrnd = interp1d(np.log(rb_rlam), np.log(np.maximum(rb_lam, 1e-6)), fill_value="extrapolate")

    z_eff = float(ctx["z_eff"])
    eta_max = params.domain_bounds.eta_R_max
    use_blind_eta = params.physics_assumptions.estimate_eta_R_from_randoms

    def predict_var_dlam(l1h: FloatArray, mu_2h: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        l1_a = np.maximum(np.asarray(l1h, dtype=np.float64), 1.0)
        mu_a = np.maximum(np.asarray(mu_2h, dtype=np.float64), 0.1)
        lob_eff = l1_a + mu_a
        rlam_eff = (1.0 + z_eff) * ((lob_eff / 100.0) ** 0.2)
        lr = np.clip(np.log(rlam_eff), math.log(rb_rlam[0]) - 0.3, math.log(rb_rlam[-1]) + 0.3)
        dshot = np.clip(f_dshot(lr), 0.25, 1.10)
        xi_rnd = np.exp(f_xirnd(lr))
        v_fix = dshot * mu_a + (mu_a ** 2) * xi_rnd

        if not use_blind_eta or eta_R_fn is None:
            lrnd = np.exp(f_lrnd(lr))
            mu_bkg = np.minimum(lrnd, mu_a)
            mu_lss = np.maximum(mu_a - mu_bkg, 0.0)
            eta_R = (2.0 * mu_bkg + 1.2 * mu_lss) * 0.2 / np.maximum(lob_eff, 1.0)
            var_pred = v_fix / (np.maximum(1.0 - eta_R, 0.50) ** 2)
        else:
            eta_R = eta_R_fn(lob_eff)
            var_pred = v_fix / (np.maximum(1.0 - eta_R, 1.0 - eta_max) ** 2)

        D_lam = var_pred / np.maximum(mu_a, 0.1)
        return var_pred, D_lam, eta_R

    def predict_sig(l1h: FloatArray, mu_2h: FloatArray, a_2h: FloatArray) -> FloatArray:
        mu_a = np.maximum(np.asarray(mu_2h, dtype=np.float64), 0.1)
        a_a = np.maximum(np.asarray(a_2h, dtype=np.float64), 0.05)
        var_pred, _, _ = predict_var_dlam(l1h, mu_a)
        return np.clip(np.sqrt(np.log(1.0 + var_pred / ((mu_a + a_a) ** 2))), 0.18, 1.15)

    f_mis = float(prof_p["f_mis"]) if prof_p is not None else 0.25
    tau_mis = float(prof_p["tau_mis"]) if prof_p is not None else 0.18
    return {
        "predict_sig": predict_sig,
        "predict_var_dlam": predict_var_dlam,
        "f_mis": f_mis,
        "tau_mis": tau_mis,
        "use_two_way_corr_1h_2h": bool(params.physics_assumptions.use_two_way_corr_1h_2h),
    }
