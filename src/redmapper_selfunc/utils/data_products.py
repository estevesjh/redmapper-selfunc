"""Pydantic dataclasses representing the blind Estimator data products.

Strictly blind: zero simulation truth columns exist on any Estimator data product.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

_ARRAY_CFG = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(config=_ARRAY_CFG)
class SkyTileRichnessStack:
    """Per-sky-tile blind 44-cell cluster measurements and random sufficient statistics.

    Attributes:
        tile_idx: Sequential tile index in the sky-tile manifest.
        hp8_pixel: HEALPix ``nside=8`` NEST pixel ID of this sky tile.
        cluster_id: Cluster identifier array of shape ``(n_cls,)``.
        ra_deg: Cluster right ascension in degrees, shape ``(n_cls,)``.
        dec_deg: Cluster declination in degrees, shape ``(n_cls,)``.
        z_lam: Observed cluster redshift, shape ``(n_cls,)``.
        lam_ob: Observed richness, shape ``(n_cls,)``.
        sc_bin: Color-slice index in ``[0, n_color_slices)``, shape ``(n_cls,)``.
        R_lam_hiMpc: Comoving aperture radius in h^-1 Mpc, shape ``(n_cls,)``.
        fg_cen: Center mask visibility fraction, shape ``(n_cls,)``.
        fg_ring: Per-ring mask visibility fraction, shape ``(n_cls, n_rings)``.
        area_ring_eff: Unmasked comoving ring area in h^-2 Mpc^2, shape ``(n_cls, n_rings)``.
        n_tot_cell: Total surface density per unit s, shape ``(n_cls, n_cells)``.
        lam_rm_op: Central aperture richness operator, shape ``(n_cls,)``.
        n_ap_unw: Unweighted red-sequence galaxy count inside R_lambda, shape ``(n_cls,)``.
        tile_id: HEALPix tile ID per cluster, shape ``(n_cls,)``.
        rnd_cnt_s: Random sightline count per color slice, shape ``(n_color_slices,)``.
        rnd_sum_s: Random density sum per color slice, shape ``(n_color_slices, n_cells)``.
        rnd_cnt_zl: Random sightline count per (z, lambda) bin, shape ``(n_zc, n_lc)``.
        rnd_mean_n_zl: Random mean density per (z, lambda) bin, shape ``(n_zc, n_lc, n_cells)``.
        rnd_m2_tot_zl: Centered sum of outer products (Chan/Welford), shape ``(n_zc, n_lc, n_cells, n_cells)``.
        rnd_m2_ab_zl: Centered half-split cross sum of outer products, shape ``(n_zc, n_lc, n_cells, n_cells)``.
        rnd_mean_lrm_zl: Random mean aperture richness per (z, lambda) bin, shape ``(n_zc, n_lc)``.
        rnd_m2_lrm_tot_zl: Centered sum of squared aperture richness, shape ``(n_zc, n_lc)``.
        rnd_m2_lrm_ab_zl: Centered half-split aperture richness cross sum, shape ``(n_zc, n_lc)``.
        rnd_m2_nlrm_tot_zl: Centered cross sum between cell density and aperture richness, shape ``(n_zc, n_lc, n_cells)``.
        rnd_m2_nlrm_ab_zl: Centered half-split cross sum between cell density and aperture richness, shape ``(n_zc, n_lc, n_cells)``.
        samp_n: Random subsample surface density, shape ``(n_samp, n_cells)``.
        samp_lrm: Random subsample aperture richness, shape ``(n_samp,)``.
        samp_z: Random subsample redshift, shape ``(n_samp,)``.
        samp_lob: Random subsample observed richness, shape ``(n_samp,)``.
        samp_sc: Random subsample color-slice index, shape ``(n_samp,)``.
        R_over_Rlambda_edges: Scaled radial edges, shape ``(n_rings + 1,)``.
        n_aperture_annuli: Number of inner annuli inside x <= 1.
        Delta_s_widths: Color-band widths, shape ``(n_color_bands,)``.
        z_cov_edges: Redshift covariance bin edges, shape ``(n_zc + 1,)``.
        lam_cov_edges: Richness covariance bin edges, shape ``(n_lc + 1,)``.
        s_mid_list: Color-slice midpoint values s(z), shape ``(n_color_slices,)``.
        tile_timings: Serialized ``@timed`` snapshot for this sky tile.
    """

    tile_idx: int
    hp8_pixel: int
    cluster_id: IntArray
    ra_deg: FloatArray
    dec_deg: FloatArray
    z_lam: FloatArray
    lam_ob: FloatArray
    sc_bin: IntArray
    R_lam_hiMpc: FloatArray
    fg_cen: FloatArray
    fg_ring: FloatArray
    area_ring_eff: FloatArray
    n_tot_cell: FloatArray
    lam_rm_op: FloatArray
    n_ap_unw: FloatArray
    tile_id: IntArray
    rnd_cnt_s: IntArray
    rnd_sum_s: FloatArray
    rnd_cnt_zl: IntArray
    rnd_mean_n_zl: FloatArray
    rnd_m2_tot_zl: FloatArray
    rnd_m2_ab_zl: FloatArray
    rnd_mean_lrm_zl: FloatArray
    rnd_m2_lrm_tot_zl: FloatArray
    rnd_m2_lrm_ab_zl: FloatArray
    rnd_m2_nlrm_tot_zl: FloatArray
    rnd_m2_nlrm_ab_zl: FloatArray
    samp_n: FloatArray
    samp_lrm: FloatArray
    samp_z: FloatArray
    samp_lob: FloatArray
    samp_sc: IntArray
    R_over_Rlambda_edges: FloatArray
    n_aperture_annuli: int
    Delta_s_widths: FloatArray
    z_cov_edges: FloatArray
    lam_cov_edges: FloatArray
    s_mid_list: FloatArray
    tile_timings: dict[str, dict[str, Any]]


@dataclass(config=_ARRAY_CFG)
class FullSkyRichnessStack:
    """Pooled full-sky blind richness-density stack (``richness_field_stack.h5``).

    Attributes:
        cluster_id: Cluster identifier array, shape ``(n_cls,)``.
        ra_deg: Right ascension in degrees, shape ``(n_cls,)``.
        dec_deg: Declination in degrees, shape ``(n_cls,)``.
        z_lam: Observed cluster redshift, shape ``(n_cls,)``.
        lam_ob: Observed richness, shape ``(n_cls,)``.
        sc_bin: Color-slice index, shape ``(n_cls,)``.
        R_lam_hiMpc: Comoving aperture radius in h^-1 Mpc, shape ``(n_cls,)``.
        fg_cen: Center mask visibility fraction, shape ``(n_cls,)``.
        fg_ring: Per-ring mask visibility fraction, shape ``(n_cls, n_rings)``.
        area_ring_eff: Unmasked comoving ring area in h^-2 Mpc^2, shape ``(n_cls, n_rings)``.
        n_tot_cell: Total surface density per unit s, shape ``(n_cls, n_cells)``.
        lam_rm_op: Central aperture richness operator, shape ``(n_cls,)``.
        n_ap_unw: Unweighted red-sequence galaxy count inside R_lambda, shape ``(n_cls,)``.
        tile_id: HEALPix tile ID per cluster, shape ``(n_cls,)``.
        rnd_cnt_s: Random sightline count per color slice, shape ``(n_color_slices,)``.
        rnd_mean_s: Mean random surface density per color slice, shape ``(n_color_slices, n_cells)``.
        rnd_cnt_zl: Random count per (z, lambda) bin, shape ``(n_zc, n_lc)``.
        rnd_mean_zl: Mean random density per (z, lambda) bin, shape ``(n_zc, n_lc, n_cells)``.
        rnd_cov_tot_zl: Total random covariance per (z, lambda) bin, shape ``(n_zc, n_lc, n_cells, n_cells)``.
        rnd_cov_ab_zl: Half-split clustering random covariance, shape ``(n_zc, n_lc, n_cells, n_cells)``.
        rnd_lrm_mean_zl: Mean random aperture richness, shape ``(n_zc, n_lc)``.
        rnd_lrm_var_zl: Total random aperture richness variance, shape ``(n_zc, n_lc)``.
        rnd_lrm_var_ab_zl: Half-split random aperture richness variance, shape ``(n_zc, n_lc)``.
        rnd_c0_tot_zl: Total random cell-to-aperture cross-covariance, shape ``(n_zc, n_lc, n_cells)``.
        rnd_c0_ab_zl: Half-split random cell-to-aperture cross-covariance, shape ``(n_zc, n_lc, n_cells)``.
        samp_n: Random subsample surface density, shape ``(n_samp, n_cells)``.
        samp_lrm: Random subsample aperture richness, shape ``(n_samp,)``.
        samp_z: Random subsample redshift, shape ``(n_samp,)``.
        samp_lob: Random subsample observed richness, shape ``(n_samp,)``.
        samp_sc: Random subsample color-slice index, shape ``(n_samp,)``.
        R_over_Rlambda_edges: Scaled radial edges, shape ``(n_rings + 1,)``.
        n_aperture_annuli: Number of inner annuli inside x <= 1.
        Delta_s_widths: Color-band widths, shape ``(n_color_bands,)``.
        z_cov_edges: Redshift covariance bin edges, shape ``(n_zc + 1,)``.
        lam_cov_edges: Richness covariance bin edges, shape ``(n_lc + 1,)``.
        s_mid_list: Color-slice midpoint values s(z), shape ``(n_color_slices,)``.
        tile_timing_summary: Aggregated min/median/p95/max timings across sky tiles.
    """

    cluster_id: IntArray
    ra_deg: FloatArray
    dec_deg: FloatArray
    z_lam: FloatArray
    lam_ob: FloatArray
    sc_bin: IntArray
    R_lam_hiMpc: FloatArray
    fg_cen: FloatArray
    fg_ring: FloatArray
    area_ring_eff: FloatArray
    n_tot_cell: FloatArray
    lam_rm_op: FloatArray
    n_ap_unw: FloatArray
    tile_id: IntArray
    rnd_cnt_s: IntArray
    rnd_mean_s: FloatArray
    rnd_cnt_zl: IntArray
    rnd_mean_zl: FloatArray
    rnd_cov_tot_zl: FloatArray
    rnd_cov_ab_zl: FloatArray
    rnd_lrm_mean_zl: FloatArray
    rnd_lrm_var_zl: FloatArray
    rnd_lrm_var_ab_zl: FloatArray
    rnd_c0_tot_zl: FloatArray
    rnd_c0_ab_zl: FloatArray
    samp_n: FloatArray
    samp_lrm: FloatArray
    samp_z: FloatArray
    samp_lob: FloatArray
    samp_sc: IntArray
    R_over_Rlambda_edges: FloatArray
    n_aperture_annuli: int
    Delta_s_widths: FloatArray
    z_cov_edges: FloatArray
    lam_cov_edges: FloatArray
    s_mid_list: FloatArray
    tile_timing_summary: dict[str, dict[str, Any]]


@dataclass(config=_ARRAY_CFG)
class RichnessProfileCalibration:
    """Blind joint stacked-profile and counts calibration for one redshift slice.

    Attributes:
        z_label: Redshift slice label (e.g. ``z020_035``).
        z_cov_idx: Index into ``z_cov_edges``.
        z_min: Lower redshift edge.
        z_max: Upper redshift edge.
        z_eff: Mean cluster redshift in the slice.
        dz_ds: Local slope dz / ds measured from the slice.
        A2h_kk_20: Blind two-halo clustering amplitude from random autocorrelation.
        beta_bh: Halo-bias richness slope d ln b_h / d ln M.
        profile_params: Calibrated 1-halo radial profile and color parameters.
        schechter_params: Calibrated intrinsic richness function parameters.
        sightline_params: Calibrated 2-halo sightline projection parameters.
        xi_summary: Summary of xi_ll dispersion, eta_R, corr_1h_2h, and D_lam at pivot.
        eta_R_bins: Per-bin adaptive-aperture slope diagnostics.
        b_bg_stack: Per-bin profiled local background scaling b_bg and db.
        stack_profiles: Per-bin observed vs. modeled stacked profiles and uncertainties.
        blind_prior_obs: Blind outer-ring and random-sky quantile calibration observables.
        logL_counts: Profiled Poisson cluster-counts log-likelihood.
        chi2_perp: Orthogonal stacked-profile chi-squared.
        chi2_red_stack: Reduced stacked-profile chi-squared.
        opt_success: Whether L-BFGS-B converged cleanly.
        opt_nit: Number of L-BFGS-B iterations in the final selection optimization.
        cal_runtime_s: Wall time in seconds for calibrating this slice.
        worker_timings: Serialized ``@timed`` snapshot from the worker process.
    """

    z_label: str
    z_cov_idx: int
    z_min: float
    z_max: float
    z_eff: float
    dz_ds: float
    A2h_kk_20: float
    beta_bh: float
    profile_params: dict[str, float]
    schechter_params: dict[str, float]
    sightline_params: dict[str, float]
    xi_summary: dict[str, float]
    eta_R_bins: list[dict[str, float]]
    b_bg_stack: dict[str, dict[str, float]]
    stack_profiles: dict[str, dict[str, Any]]
    blind_prior_obs: dict[str, float]
    logL_counts: float
    chi2_perp: float
    chi2_red_stack: float
    opt_success: bool
    opt_nit: int
    cal_runtime_s: float
    worker_timings: dict[str, dict[str, Any]]


@dataclass(config=_ARRAY_CFG)
class MemberRichnessInference:
    """Blind per-cluster lambda_1h posterior deconvolution and forward bridge for one redshift slice.

    Attributes:
        z_label: Redshift slice label.
        z_min: Lower redshift edge.
        z_max: Upper redshift edge.
        alpha_poor: Fitted orthogonal amplitude for poorer-neighbor templates.
        alpha_rich: Fitted orthogonal amplitude for richer-neighbor templates.
        alpha_perc: Fitted orthogonal amplitude for richer-neighbor percolation shadow.
        deconvolution_bins: Per-bin 2-component deconvolution parameters and diagnostics.
        bridge_params: Compact power-law forward-bridge selection parameters.
        lagrange_diag: Summary of 3-point Lagrange mode boundary/bimodality fractions.
        inference_runtime_s: Wall time in seconds for this slice.
        cluster_idx: Original indices into ``FullSkyRichnessStack`` arrays.
        cluster_id: Cluster identifiers.
        ra_deg: Right ascension in degrees.
        dec_deg: Declination in degrees.
        z_lam: Observed cluster redshift.
        lam_ob: Observed richness.
        R_lam_hiMpc: Comoving aperture radius in h^-1 Mpc.
        lam_1h_mean: 2-component deconvolved posterior mean lambda_1h.
        lam_1h_median: Posterior median lambda_1h.
        lam_1h_mode: 3-point Lagrange likelihood mode lambda_1h.
        lam_1h_std: Posterior standard deviation of lambda_1h.
        lam_1h_q16: Posterior 16th percentile of lambda_1h.
        lam_1h_q84: Posterior 84th percentile of lambda_1h.
        lam_1h_draw: Random draw from the deconvolved lambda_1h posterior.
        lam_1h_hyb_mean: Hybrid Stage-A-prior posterior mean lambda_1h.
        lam_1h_hyb_draw: Random draw from the hybrid posterior.
        lam_1h_freq: Prior-free profile likelihood expectation lambda_1h.
        lam_2h_mean: Mean projected richness lam_ob - lam_1h_mean.
        lam_2h_draw: Posterior draw projected richness lam_ob - lam_1h_draw.
        f_1h_mean: Mean member fraction lam_1h_mean / lam_ob.
        chi2_profile: Reduced per-cluster profile chi-squared (43 dof).
        n_valid_rings: Number of unmasked rings per cluster.
        b_bg_local: Local background scaling applied to this cluster's bin.
        n_neighbors: Count of catalog neighbors within x_ij <= 2 and |Delta s| <= 2.75.
        bin_idx: Observed-richness bin index.
        quality_flag: Bitmask quality flag (0 = clean).
        worker_timings: Serialized ``@timed`` snapshot from the worker process.
    """

    z_label: str
    z_min: float
    z_max: float
    alpha_poor: float
    alpha_rich: float
    alpha_perc: float
    deconvolution_bins: list[dict[str, Any]]
    bridge_params: dict[str, float]
    lagrange_diag: dict[str, float] | None
    inference_runtime_s: float
    cluster_idx: IntArray
    cluster_id: IntArray
    ra_deg: FloatArray
    dec_deg: FloatArray
    z_lam: FloatArray
    lam_ob: FloatArray
    R_lam_hiMpc: FloatArray
    lam_1h_mean: FloatArray
    lam_1h_median: FloatArray
    lam_1h_mode: FloatArray
    lam_1h_std: FloatArray
    lam_1h_q16: FloatArray
    lam_1h_q84: FloatArray
    lam_1h_draw: FloatArray
    lam_1h_hyb_mean: FloatArray
    lam_1h_hyb_draw: FloatArray
    lam_1h_freq: FloatArray
    lam_2h_mean: FloatArray
    lam_2h_draw: FloatArray
    f_1h_mean: FloatArray
    chi2_profile: FloatArray
    n_valid_rings: IntArray
    b_bg_local: FloatArray
    n_neighbors: IntArray
    bin_idx: IntArray
    quality_flag: IntArray
    worker_timings: dict[str, dict[str, Any]]
