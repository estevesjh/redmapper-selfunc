"""Layer 3 selection models: sightline distributions, sightline kernel, Schechter phi_1h, and percolation."""

from __future__ import annotations

from redmapper_selfunc.selection.percolation import (
    outer_percolation_window,
    percolation_survival,
)
from redmapper_selfunc.selection.sightline_distributions import (
    CompoundNegativeBinomialKernelConfig,
    CoxLevyLogNormalKernelConfig,
    EmgOrExponentialKernelConfig,
    OffsetLogNormalKernelConfig,
    SightlineDistributionConfig,
    SightlineDistributionResult,
    SightlineKernelType,
    discrete_tempered_group_jump_weights,
    evaluate_sightline_distribution,
    offset_lognormal_from_cumulants,
    parse_sightline_distribution_config,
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
    "CompoundNegativeBinomialKernelConfig",
    "CoxLevyLogNormalKernelConfig",
    "EmgOrExponentialKernelConfig",
    "OffsetLogNormalKernelConfig",
    "SightlineDistributionConfig",
    "SightlineDistributionResult",
    "SightlineKernelType",
    "compute_frame_a_corr_1h_2h",
    "compute_frame_a_mu2h_and_offset",
    "corr_1h_2h_to_log_rho12",
    "discrete_tempered_group_jump_weights",
    "eval_sightline_kernel_params",
    "eval_uncorrelated_kernel_params",
    "evaluate_sightline_distribution",
    "host_var_frac_and_sig_y1",
    "moments_2h_uncorrelated",
    "offset_lognormal_from_cumulants",
    "outer_percolation_window",
    "p_lob_given_l1h_calibration",
    "p_lob_given_l1h_percolated",
    "parse_sightline_distribution_config",
    "percolation_survival",
    "schechter_phi_1h",
    "schechter_phi_1h_tapered",
    "selection_function_S_lambda",
    "shifted_lognormal_fcont_pdf",
    "solve_truncated_log_mean",
    "truncated_detected_mean_2h",
]
