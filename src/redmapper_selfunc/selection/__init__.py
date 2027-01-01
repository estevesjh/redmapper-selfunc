"""Layer 3 selection models: sightline richness kernel, Schechter phi_1h, percolation, and neighbor overlap."""

from __future__ import annotations

from redmapper_selfunc.selection.neighbor_overlap import (
    ExpPLClusteringParams,
    NeighborOverlapConfig,
    NeighborOverlapResult,
    color_overlap_attenuation,
    compute_neighbor_overlap_loss_distribution,
    nfw_in_disc_overlap_fraction,
    redmapper_nfw_filter_unnorm,
    redmapper_nfw_norm,
    two_disc_overlap_fraction,
)
from redmapper_selfunc.selection.percolation import (
    outer_percolation_window,
    percolation_survival,
)
from redmapper_selfunc.selection.sightline_kernel import (
    compute_frame_a_corr_1h_2h,
    compute_frame_a_mu2h_and_offset,
    corr_1h_2h_to_log_rho12,
    eval_sightline_kernel_params,
    eval_uncorrelated_kernel_params,
    host_var_frac_and_sig_y1,
    moments_2h_uncorrelated,
    p_lob_given_l1h_calibration,
    p_lob_given_l1h_percolated,
    schechter_phi_1h,
    schechter_phi_1h_tapered,
    selection_function_S_lambda,
    shifted_lognormal_fcont_pdf,
    solve_truncated_log_mean,
    truncated_detected_mean_2h,
)

__all__ = [
    "ExpPLClusteringParams",
    "NeighborOverlapConfig",
    "NeighborOverlapResult",
    "color_overlap_attenuation",
    "compute_neighbor_overlap_loss_distribution",
    "compute_frame_a_corr_1h_2h",
    "compute_frame_a_mu2h_and_offset",
    "corr_1h_2h_to_log_rho12",
    "eval_sightline_kernel_params",
    "eval_uncorrelated_kernel_params",
    "host_var_frac_and_sig_y1",
    "moments_2h_uncorrelated",
    "nfw_in_disc_overlap_fraction",
    "outer_percolation_window",
    "p_lob_given_l1h_calibration",
    "p_lob_given_l1h_percolated",
    "percolation_survival",
    "redmapper_nfw_filter_unnorm",
    "redmapper_nfw_norm",
    "schechter_phi_1h",
    "schechter_phi_1h_tapered",
    "selection_function_S_lambda",
    "shifted_lognormal_fcont_pdf",
    "solve_truncated_log_mean",
    "truncated_detected_mean_2h",
    "two_disc_overlap_fraction",
]
