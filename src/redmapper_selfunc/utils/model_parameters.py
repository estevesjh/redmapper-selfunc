"""Pydantic dataclasses for every tunable model parameter, prior, bound, and switch."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass

_STRICT_CFG = ConfigDict(extra="forbid", validate_assignment=True)


@dataclass(config=_STRICT_CFG)
class ModelParameter:
    """Single optimizable or fixed physical parameter with optional Gaussian prior.

    Attributes:
        init: Initial value in physical units.
        lo: Lower bound in physical units.
        hi: Upper bound in physical units.
        fixed: If True, hold fixed at ``init`` during optimization.
        scale: Optimization parameterization (``linear`` or ``log``).
        prior_mean: Optional Gaussian prior mean in physical units.
        prior_sigma: Optional Gaussian prior standard deviation in physical units.
    """

    init: float
    lo: float
    hi: float
    fixed: bool = False
    scale: Literal["linear", "log"] = "linear"
    prior_mean: float | None = None
    prior_sigma: float | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> ModelParameter:
        if self.lo > self.hi:
            raise ValueError(f"Lower bound {self.lo} exceeds upper bound {self.hi}")
        if self.scale == "log" and self.lo <= 0.0:
            raise ValueError(f"Log-scaled parameter requires lo > 0, got {self.lo}")
        if self.prior_sigma is not None and self.prior_sigma <= 0.0:
            raise ValueError(f"prior_sigma must be positive, got {self.prior_sigma}")
        return self

    def to_opt(self, val: float | None = None) -> float:
        """Transform a physical value into optimizer coordinates."""
        v = self.init if val is None else val
        return math.log(v) if self.scale == "log" else float(v)

    def from_opt(self, opt_val: float) -> float:
        """Transform an optimizer coordinate back to physical units."""
        return math.exp(opt_val) if self.scale == "log" else float(opt_val)

    def opt_bounds(self) -> tuple[float, float]:
        """Return ``(lo, hi)`` bounds in optimizer coordinates."""
        if self.scale == "log":
            return (math.log(self.lo), math.log(self.hi))
        return (self.lo, self.hi)


@dataclass(config=_STRICT_CFG)
class PhysicsAssumptions:
    """Boolean model switches controlling physical approximations in the Estimator.

    Attributes:
        estimate_eta_R_from_randoms: Self-calibrate adaptive-aperture slope eta_R from data.
        use_pmem_invariant_response: Use membership-invariant linear 2-halo response kernels.
        use_correlated_sightline_kernel: Use Frame A correlated truncated 2-halo kernel.
        use_lagrange_mode_constraint: Record 3-point Lagrange profile mode diagnostic.
        float_local_lambda_rnd: Profile a free local background scaling b_bg per richness bin.
        use_two_way_corr_1h_2h: Use two-way coupled matched-filter 1h-2h correlation.
        use_woodbury_background_update: Apply rank-1 Woodbury local-background update in inference.
        include_inner_core_in_background_fit: Include the inner x < 0.2 disc in b_bg profiling.
        apply_mask_weights_in_annular_prior: Apply fracgood/geometry weights in outer-ring observables.
        use_correlated_kernel_in_bridge: Use the correlated kernel in the forward-bridge fit.
        clip_two_way_corr_1h_2h: Clip two-way corr_1h_2h at domain_bounds.corr_1h_2h_max.
    """

    estimate_eta_R_from_randoms: bool = True
    use_pmem_invariant_response: bool = True
    use_correlated_sightline_kernel: bool = True
    use_lagrange_mode_constraint: bool = True
    float_local_lambda_rnd: bool = False
    use_two_way_corr_1h_2h: bool = True
    use_woodbury_background_update: bool = False
    include_inner_core_in_background_fit: bool = True
    apply_mask_weights_in_annular_prior: bool = True
    use_correlated_kernel_in_bridge: bool = True
    clip_two_way_corr_1h_2h: bool = True


@dataclass(config=_STRICT_CFG)
class RadialProfileParams:
    """Parameters of the 1-halo truncated Einasto profile, mis-centering, and color bands.

    Attributes:
        r_s_lambda20_hiMpc: Einasto scale radius at lambda_1h = 20 in h^-1 Mpc.
        beta_r_s: Power-law slope of r_s with lambda_1h.
        r_t_lambda20_hiMpc: 3D truncation radius at lambda_1h = 20 in h^-1 Mpc.
        alpha_einasto: Einasto profile shape index alpha_E.
        f_mis: Mis-centered cluster fraction.
        tau_mis: Mis-centering offset scale in units of R_lambda.
        logit_f_blue_mid: Log-odds of the blue-mid 1-halo color band relative to core.
        logit_f_red_mid: Log-odds of the red-mid 1-halo color band relative to core.
        logit_f_far_wing: Log-odds of the far-wing 1-halo color band relative to core.
        p_perc: Amplitude of the outer percolation exclusion dip.
        sigma_profile_shape: Intrinsic fractional 1-halo profile shape scatter.
    """

    r_s_lambda20_hiMpc: ModelParameter
    beta_r_s: ModelParameter
    r_t_lambda20_hiMpc: ModelParameter
    alpha_einasto: ModelParameter
    f_mis: ModelParameter
    tau_mis: ModelParameter
    logit_f_blue_mid: ModelParameter
    logit_f_red_mid: ModelParameter
    logit_f_far_wing: ModelParameter
    p_perc: ModelParameter
    sigma_profile_shape: ModelParameter


@dataclass(config=_STRICT_CFG)
class RichnessFunctionParams:
    """Schechter parameters for the intrinsic 1-halo richness abundance phi_1h(lambda_1h).

    Attributes:
        lambda_star: Exponential cutoff richness lambda_star.
        alpha_schechter: Power-law slope alpha_sch.
    """

    lambda_star: ModelParameter
    alpha_schechter: ModelParameter


@dataclass(config=_STRICT_CFG)
class SightlineProjectionParams:
    """Parameters of the 2-halo sightline richness distribution P(lambda_2h | lambda_1h).

    Attributes:
        lambda_lss_lambda20: Correlated LSS richness at lambda_1h = 20.
        beta_mu_2h: Power-law slope of correlated LSS richness with lambda_1h.
        sigma_ln_lambda_2h_lambda20: Log-scatter of shifted lambda_2h at lambda_1h = 20.
        gamma_sigma_2h: Power-law evolution of log-scatter with lambda_1h.
        beta_local_env: Local-environment offset scaling relative to lambda_rnd.
    """

    lambda_lss_lambda20: ModelParameter
    beta_mu_2h: ModelParameter
    sigma_ln_lambda_2h_lambda20: ModelParameter
    gamma_sigma_2h: ModelParameter
    beta_local_env: ModelParameter


@dataclass(config=_STRICT_CFG)
class PercolationParams:
    """Rank-percolation survival S_perc and outer exclusion window w_perc parameters.

    Attributes:
        percolation_bkg_coeff: Background threshold multiplier in S_perc.
        percolation_steepness: Survival scale factor k_perc relative to lambda_1h.
        percolation_power_index: Exponential steepness index in S_perc.
        w_perc_x0: Scaled-radius center of the outer percolation exclusion dip.
        w_perc_sigma: Scaled-radius width of the outer percolation exclusion dip.
        w_perc_max: Maximum fractional exclusion depth of w_perc.
        w_perc_lambda_pivot: Richness pivot for the w_perc amplitude scaling.
        w_perc_power_index: Richness power-law index for the w_perc amplitude.
    """

    percolation_bkg_coeff: float = 1.25
    percolation_steepness: float = 4.20
    percolation_power_index: float = 2.50
    w_perc_x0: float = 1.20
    w_perc_sigma: float = 0.35
    w_perc_max: float = 0.80
    w_perc_lambda_pivot: float = 15.0
    w_perc_power_index: float = 0.70


@dataclass(config=_STRICT_CFG)
class RichnessCorrelationParams:
    """Parameters for the 1-halo to 2-halo richness correlation corr_1h_2h.

    Attributes:
        delta_mis_slope: Fractional richness drop per unit tau_mis when mis-centered.
        delta_mis_max: Maximum fractional mis-centering richness drop.
        sigma_intr_1h: Intrinsic fixed-aperture scatter of lambda_1h at fixed mass.
        sigma_intr_1h_baseline: Baseline intrinsic scatter for one-way correlation mode.
        eta_2h_frac_max: Upper cap on eta_2 / eta_R in the two-way coupled model.
        eta_1h_min: Lower bound on eta_1 in the two-way coupled model.
    """

    delta_mis_slope: float = 1.80
    delta_mis_max: float = 0.50
    sigma_intr_1h: float = 0.25
    sigma_intr_1h_baseline: float = 0.15
    eta_2h_frac_max: float = 0.85
    eta_1h_min: float = 0.02


@dataclass(config=_STRICT_CFG)
class CovarianceParams:
    """Random-sky, environment-boost, and Schur-conditioned covariance controls.

    Attributes:
        cov_offdiag_scale: Power-law exponent scaling clustered 2-halo covariance with rho_2h.
        f_env_scale: Empirical calibration prefactor for the outer environment boost.
        f_env_min: Lower bound on f_env and f_env_clust.
        f_env_max: Upper bound on f_env and f_env_clust.
        cov_rel_floor_low_lambda: Relative diagonal systematic floor for lambda_ob < 10.
        cov_rel_floor_high_lambda: Relative diagonal systematic floor for lambda_ob >= 10.
        schur_quad_max: Upper cap on c0^T C_2h^{-1} c0 / Var(lambda_2h).
        schur_damping: Damping factor multiplying the Schur rank-1 subtraction.
        schur_eig_min: Minimum eigenvalue ratio retained after Schur conditioning.
        cov_diag_jitter: Additive diagonal jitter for positive-definite Cholesky inversion.
        hartlap_factor_min: Lower bound on the Hartlap precision debiasing factor.
        cov_miscentering_extra_frac: Extra mis-centering variance prefactor multiplying f_mis.
    """

    cov_offdiag_scale: float = 0.85
    f_env_scale: float = 0.94
    f_env_min: float = 1.00
    f_env_max: float = 2.50
    cov_rel_floor_low_lambda: float = 0.035
    cov_rel_floor_high_lambda: float = 0.015
    schur_quad_max: float = 0.90
    schur_damping: float = 0.80
    schur_eig_min: float = 0.20
    cov_diag_jitter: float = 1e-5
    hartlap_factor_min: float = 0.70
    cov_miscentering_extra_frac: float = 0.40


@dataclass(config=_STRICT_CFG)
class CalibrationPriors:
    """Blind priors and relative likelihood weights for profile calibration and inference.

    Attributes:
        weight_orthogonal_stack_cal: Weight on orthogonal stacked chi2 in selection optimization.
        weight_orthogonal_stack_profile: Weight on orthogonal stacked chi2 in profile optimization.
        weight_kl_member_inference: Base KL regularization weight for 2-component deconvolution.
        prior_sigma_mu_annular_rel: Relative Gaussian prior width on mu_2h(20) from outer rings.
        prior_sigma_sigma_2h_xi: Gaussian prior width on sigma_ln(20) from xi_ll.
        prior_sigma_beta_tot: Gaussian prior width on total richness-scaling slope beta_tot.
        prior_sigma_ln_beta_local: Log-Gaussian prior width on beta_local from random quantiles.
        sigma_bkg_stack: Gaussian prior width on stacked background amplitude b_bg - 1.
        sigma_bkg_cluster_min: Lower clamp on per-cluster local background scatter.
        sigma_bkg_cluster_max: Upper clamp on per-cluster local background scatter.
    """

    weight_orthogonal_stack_cal: float = 0.008
    weight_orthogonal_stack_profile: float = 1.00
    weight_kl_member_inference: float = 1.20
    prior_sigma_mu_annular_rel: float = 0.20
    prior_sigma_sigma_2h_xi: float = 0.060
    prior_sigma_beta_tot: float = 0.075
    prior_sigma_ln_beta_local: float = 0.50
    sigma_bkg_stack: float = 0.03
    sigma_bkg_cluster_min: float = 0.03
    sigma_bkg_cluster_max: float = 0.25


@dataclass(config=_STRICT_CFG)
class DomainBounds:
    """Physical and numerical domain bounds for richnesses and response functions.

    Attributes:
        lambda_cut_min: Minimum observed richness entering the catalog.
        lambda_ob_max: Maximum observed richness entering the catalog.
        lambda_1h_min: Minimum latent 1-halo member richness in quadrature.
        lambda_1h_kernel_min: Minimum lambda_1h for sightline kernel power-law evaluation.
        eta_R_max: Upper bound on the adaptive-aperture slope eta_R.
        corr_1h_2h_max: Upper bound on corr_1h_2h when clipping is active.
        beta_local_min: Lower bound on beta_local_env.
        lambda_rnd_local_min: Lower bound on the shifted log-normal offset parameter.
        lambda_rnd_local_max: Upper bound on the shifted log-normal offset parameter.
        n_lambda_bkg_min: Minimum background ratio floor in log-space profile residuals.
        f_pmem_sat_min: Minimum mean satellite membership weight f_pmem_sat.
    """

    lambda_cut_min: float = 5.0
    lambda_ob_max: float = 400.0
    lambda_1h_min: float = 0.08
    lambda_1h_kernel_min: float = 1.20
    eta_R_max: float = 0.55
    corr_1h_2h_max: float = 0.55
    beta_local_min: float = 0.08
    lambda_rnd_local_min: float = 0.25
    lambda_rnd_local_max: float = 2.20
    n_lambda_bkg_min: float = 0.05
    f_pmem_sat_min: float = 0.50


@dataclass(config=_STRICT_CFG)
class MemberInferenceParams:
    """Per-cluster member-richness deconvolution and neighbor-template parameters.

    Attributes:
        neighbor_x_max: Maximum scaled separation x_ij for neighbor template matching.
        neighbor_Delta_s_max: Maximum color-coordinate separation |Delta s_ij| for neighbors.
        neighbor_lambda_1h_frac: Approximate lambda_1h / lambda_ob fraction for neighbor r_s.
        neighbor_lambda_1h_min: Lower bound on approximate neighbor lambda_1h.
        neighbor_sigma_s: Gaussian color width for neighbor band projection.
        neighbor_color_weight: Color width for richer-neighbor percolation shadow weight.
        neighbor_shadow_scale: Radial scale multiplier for richer-neighbor shadow mask.
        neighbor_template_ridge: Ridge regularization for the 3x3 neighbor template solve.
        two_component_weight_min: Lower bound on shifted-lognormal cell offset a_k.
        bridge_kl_weight: KL weight in the forward-bridge parameter recovery.
        bridge_counts_weight: Counts log-likelihood weight in the forward-bridge fit.
    """

    neighbor_x_max: float = 10.0
    neighbor_Delta_s_max: float = 5.78
    neighbor_lambda_1h_frac: float = 0.78
    neighbor_lambda_1h_min: float = 2.50
    neighbor_sigma_s: float = 0.90
    neighbor_color_weight: float = 1.45
    neighbor_shadow_scale: float = 1.35
    neighbor_template_ridge: float = 1e-6
    two_component_weight_min: float = 0.08
    bridge_kl_weight: float = 200.0
    bridge_counts_weight: float = 0.05


@dataclass(config=_STRICT_CFG)
class OptimizerParams:
    """L-BFGS-B numerical optimization controls.

    Attributes:
        n_outer_rounds: Number of alternating profile/selection optimization rounds.
        profile_fit_maxiter_init: Max iterations for initial profile optimization.
        profile_fit_maxiter_refine: Max iterations for refined profile optimization.
        profile_fit_ftol: Function tolerance for profile optimization.
        profile_fit_eps: Finite-difference step for profile optimization.
        selection_fit_maxiter: Max iterations for sightline-selection optimization.
        selection_fit_ftol: Function tolerance for sightline-selection optimization.
        selection_fit_eps: Finite-difference step for sightline-selection optimization.
        deconvolution_maxiter: Max iterations for 2-component deconvolution per bin.
    """

    n_outer_rounds: int = Field(default=2, ge=1)
    profile_fit_maxiter_init: int = Field(default=40, ge=1)
    profile_fit_maxiter_refine: int = Field(default=22, ge=1)
    profile_fit_ftol: float = 1e-8
    profile_fit_eps: float = 5e-4
    selection_fit_maxiter: int = Field(default=85, ge=1)
    selection_fit_ftol: float = 1e-9
    selection_fit_eps: float = 1e-4
    deconvolution_maxiter: int = Field(default=140, ge=1)


@dataclass(config=_STRICT_CFG)
class QuadratureParams:
    """Gauss-Legendre, Laguerre, and spline-knot orders for numerical integrals.

    Attributes:
        gl_order_lambda_1h: Gauss-Legendre order for latent lambda_1h integrals.
        gl_order_member_inference: Gauss-Legendre order for per-cluster posterior integration.
        gl_order_lambda_ob_bin: Gauss-Legendre order for counts integration across richness bins.
        gl_order_pmem: Gauss-Legendre order for color-space p_mem expectation integrals.
        laguerre_order_miscentering: Gauss-Laguerre order for Gamma mis-centering convolution.
        azimuthal_phi_order: Azimuthal grid points for neighbor-template projection.
        n_knots_lambda_1h_calibration: Spline knots in lambda_1h during stacked calibration.
        n_knots_lambda_1h_inference: Spline knots in lambda_1h during per-cluster inference.
    """

    gl_order_lambda_1h: int = Field(default=24, ge=8)
    gl_order_member_inference: int = Field(default=96, ge=16)
    gl_order_lambda_ob_bin: int = Field(default=10, ge=4)
    gl_order_pmem: int = Field(default=12, ge=4)
    laguerre_order_miscentering: int = Field(default=4, ge=2)
    azimuthal_phi_order: int = Field(default=13, ge=5)
    n_knots_lambda_1h_calibration: int = Field(default=6, ge=4)
    n_knots_lambda_1h_inference: int = Field(default=10, ge=4)


@dataclass(config=_STRICT_CFG)
class SelectionModelParams:
    """Complete selection-model parameter container loaded from an INI file.

    Attributes:
        physics_assumptions: Boolean model toggles.
        radial_richness_profile: 1-halo Einasto, mis-centering, and color-band parameters.
        richness_function: Intrinsic Schechter abundance parameters.
        sightline_projection: 2-halo sightline richness kernel parameters.
        percolation: Rank-percolation survival and exclusion parameters.
        richness_correlation_1h_2h: 1h-2h richness correlation parameters.
        covariance: Random-sky and Schur covariance parameters.
        calibration_priors: Blind calibration priors and likelihood weights.
        domain_bounds: Physical and numerical domain bounds.
        member_richness_inference: Neighbor template and deconvolution controls.
        optimizer: L-BFGS-B numerical controls.
        quadrature: Quadrature and spline-knot orders.
    """

    physics_assumptions: PhysicsAssumptions
    radial_richness_profile: RadialProfileParams
    richness_function: RichnessFunctionParams
    sightline_projection: SightlineProjectionParams
    percolation: PercolationParams
    richness_correlation_1h_2h: RichnessCorrelationParams
    covariance: CovarianceParams
    calibration_priors: CalibrationPriors
    domain_bounds: DomainBounds
    member_richness_inference: MemberInferenceParams
    optimizer: OptimizerParams
    quadrature: QuadratureParams
