"""Unit tests for swappable sightline richness distributions P(lambda_2h)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from redmapper_selfunc.selection import (
    CompoundNegativeBinomialKernelConfig,
    CoxLevyLogNormalKernelConfig,
    EmgOrExponentialKernelConfig,
    OffsetLogNormalKernelConfig,
    SightlineDistributionConfig,
    SightlineDistributionResult,
    discrete_tempered_group_jump_weights,
    evaluate_sightline_distribution,
    offset_lognormal_from_cumulants,
    parse_sightline_distribution_config,
)
from redmapper_selfunc.utils.timing import reset_global_timings, snapshot_global_timings


class _WrapperConfig(BaseModel):
    """Helper parent model verifying discriminated union embedding."""

    model_config = ConfigDict(extra="forbid")
    sightline: SightlineDistributionConfig


@pytest.mark.parametrize(
    ("payload", "expected_cls"),
    [
        (
            {
                "kernel_type": "cox_levy_lognormal",
                "f_1g": 0.72,
                "group_kernel_type": "tempered_stable",
                "alpha_grp": -0.45,
                "w_star_grp": 3.8,
                "sigma_lss_sq": 0.12,
                "w_max_grp": 20.0,
            },
            CoxLevyLogNormalKernelConfig,
        ),
        (
            {
                "kernel_type": "compound_negative_binomial",
                "f_1g": 0.88,
                "group_kernel_type": "schechter_beta",
                "xi_hh_ww": 0.095,
            },
            CompoundNegativeBinomialKernelConfig,
        ),
        (
            {
                "kernel_type": "offset_lognormal",
                "b_0": 4.2,
                "sigma_ln": 0.31,
            },
            OffsetLogNormalKernelConfig,
        ),
        (
            {
                "kernel_type": "emg_or_exponential",
                "variant": "emg",
                "sigma_gauss": 0.75,
                "emg_exp_fraction": 0.45,
            },
            EmgOrExponentialKernelConfig,
        ),
    ],
)
def test_discriminated_union_deserialization_dict_and_json(
    payload: dict[str, Any],
    expected_cls: type[Any],
) -> None:
    """Verify dict, JSON, TypeAdapter, and nested-model deserialization for all 4 kernels."""
    adapter: TypeAdapter[SightlineDistributionConfig] = TypeAdapter(SightlineDistributionConfig)

    cfg_from_dict = adapter.validate_python(payload)
    cfg_from_json = adapter.validate_json(json.dumps(payload))
    cfg_helper_dict = parse_sightline_distribution_config(payload)
    cfg_helper_json = parse_sightline_distribution_config(json.dumps(payload))
    wrapped = _WrapperConfig.model_validate({"sightline": payload})

    assert isinstance(cfg_from_dict, expected_cls)
    assert cfg_from_dict == cfg_from_json == cfg_helper_dict == cfg_helper_json == wrapped.sightline


@pytest.mark.parametrize(
    "kernel_type",
    [
        "cox_levy_lognormal",
        "compound_negative_binomial",
        "offset_lognormal",
        "emg_or_exponential",
    ],
)
@pytest.mark.parametrize("forbidden_key", ["unknown_param", "M_200m", "lambda_true", "true_halo_mass"])
def test_extra_forbid_rejects_unknown_and_truth_keys(kernel_type: str, forbidden_key: str) -> None:
    """All 4 config models must reject unknown parameters and simulation truth keys."""
    bad_payload: dict[str, Any] = {"kernel_type": kernel_type, forbidden_key: 1.0}
    with pytest.raises(ValidationError):
        parse_sightline_distribution_config(bad_payload)
    with pytest.raises(ValidationError):
        parse_sightline_distribution_config(json.dumps(bad_payload))


def test_result_dataclass_forbids_extra_fields() -> None:
    """SightlineDistributionResult Pydantic dataclass enforces extra='forbid'."""
    grid = np.array([0.0, 1.0], dtype=np.float64)
    with pytest.raises(ValidationError):
        SightlineDistributionResult(  # type: ignore[call-arg]
            grid_lambda=grid,
            pdf=np.array([0.5, 0.5], dtype=np.float64),
            cdf=np.array([0.5, 1.0], dtype=np.float64),
            upper_tail=np.array([1.0, 0.5], dtype=np.float64),
            mean=0.5,
            variance=0.25,
            dispersion_D_lambda=0.5,
            third_central_moment=0.0,
            kernel_type="offset_lognormal",
            true_halo_mass=1e14,
        )


def test_parameter_validation_guards() -> None:
    """Verify domain validators catch invalid physical configurations."""
    with pytest.raises(ValidationError):
        CoxLevyLogNormalKernelConfig(alpha_grp=-0.80)
    with pytest.raises(ValidationError):
        CoxLevyLogNormalKernelConfig(alpha_grp=4.5)
    with pytest.raises(ValidationError):
        CoxLevyLogNormalKernelConfig(group_kernel_type="tempered_stable", alpha_grp=0.25)
    with pytest.raises(ValidationError):
        CoxLevyLogNormalKernelConfig(group_kernel_type="tempered_gamma", alpha_grp=-0.25)
    with pytest.raises(ValidationError):
        CoxLevyLogNormalKernelConfig(w_min_grp=2.0, w_max_grp=1.5)
    with pytest.raises(ValidationError):
        CoxLevyLogNormalKernelConfig(p_1g_grid=[0.1, 0.5], p_1g_weights=None)
    with pytest.raises(ValidationError):
        CompoundNegativeBinomialKernelConfig(p_1g_grid=[0.0, 0.0], p_1g_weights=[1.0, 1.0])
    with pytest.raises(ValueError, match="mu_2h"):
        evaluate_sightline_distribution(0.0, OffsetLogNormalKernelConfig())
    with pytest.raises(ValueError, match="lambda_0"):
        evaluate_sightline_distribution(
            1.0,
            EmgOrExponentialKernelConfig(variant="zero_inflated_exponential", f_zero=0.0, lambda_0=2.0),
        )


def test_discrete_tempered_group_jump_weights_canonical_convention() -> None:
    """Verify canonical alpha_grp in (-0.75, 4.0], continuity across 0, and w_eff = (alpha+1)*w_star."""
    dx = 0.05
    n_fft = 4096
    xk = np.arange(n_fft, dtype=np.float64) * dx
    w_star = 4.0

    for alpha in (-0.50, -0.10, -0.001, 0.0, 0.001, 0.10, 0.50, 1.50, 3.0):
        nu_u = discrete_tempered_group_jump_weights(dx, n_fft, alpha, w_star)
        assert nu_u[0] == 0.0
        assert np.all(nu_u >= 0.0)
        assert float(np.sum(xk * nu_u)) == pytest.approx(1.0, rel=1e-12)
        w_eff = float(np.sum((xk**2) * nu_u))
        m3_u = float(np.sum((xk**3) * nu_u))
        assert w_eff == pytest.approx((alpha + 1.0) * w_star, rel=2e-3)
        assert m3_u == pytest.approx((alpha + 1.0) * (alpha + 2.0) * (w_star**2), rel=4e-3)


def _assert_distribution_invariants(
    res: SightlineDistributionResult,
    *,
    expected_mean: float,
    is_discrete_fft: bool,
    mean_rtol: float = 1e-4,
    var_rtol: float = 2e-3,
    mu3_rtol: float = 1e-2,
) -> None:
    """Assert normalization, positivity, monotonicity, and analytical vs numerical moments."""
    d_lam = float(res.grid_lambda[1] - res.grid_lambda[0])
    assert res.grid_lambda[0] == 0.0
    assert np.all(np.diff(res.grid_lambda) > 0.0)
    assert np.all(np.isfinite(res.pdf))
    assert np.all(res.pdf >= 0.0)
    assert np.all((res.cdf >= 0.0) & (res.cdf <= 1.0))
    assert np.all((res.upper_tail >= 0.0) & (res.upper_tail <= 1.0))
    assert np.all(np.diff(res.cdf) >= -1e-12)
    assert np.all(np.diff(res.upper_tail) <= 1e-12)
    assert res.upper_tail[0] == pytest.approx(1.0, abs=1e-12)
    assert res.upper_tail[-1] < 1e-4
    assert res.mean == pytest.approx(expected_mean, rel=1e-10)
    assert res.dispersion_D_lambda == pytest.approx(res.variance / res.mean, rel=1e-12)

    if is_discrete_fft:
        pmf = res.pdf * d_lam
        norm_num = float(np.sum(pmf))
        mean_num = float(np.sum(res.grid_lambda * pmf))
        var_num = float(np.sum(((res.grid_lambda - mean_num) ** 2) * pmf))
        mu3_num = float(np.sum(((res.grid_lambda - mean_num) ** 3) * pmf))
    else:
        norm_num = res.zero_atom_mass + float(np.trapezoid(res.pdf, res.grid_lambda))
        mean_num = float(np.trapezoid(res.grid_lambda * res.pdf, res.grid_lambda))
        m2_num = float(np.trapezoid((res.grid_lambda**2) * res.pdf, res.grid_lambda))
        m3_num = float(np.trapezoid((res.grid_lambda**3) * res.pdf, res.grid_lambda))
        var_num = m2_num - mean_num**2
        mu3_num = m3_num - 3.0 * m2_num * mean_num + 2.0 * (mean_num**3)

    assert norm_num == pytest.approx(1.0, abs=2e-3)
    assert mean_num == pytest.approx(res.mean, rel=mean_rtol, abs=2e-3)
    assert var_num == pytest.approx(res.variance, rel=var_rtol, abs=5e-3)
    assert mu3_num == pytest.approx(res.third_central_moment, rel=mu3_rtol, abs=2e-2)


def test_cox_levy_lognormal_variants_and_exact_moments() -> None:
    """Verify Cox-Levy tempered-stable, tempered-Gamma, and zero-LSS exact moments."""
    mu_2h = 5.2
    w_1g = [0.05, 0.15, 0.25, 0.35, 0.50, 0.70, 0.90]
    p_1g = [0.28, 0.24, 0.18, 0.13, 0.09, 0.05, 0.03]

    # 1. Tempered-stable (canonical alpha_grp = -0.50 <= 0) with Log-Normal LSS
    cfg_ts = CoxLevyLogNormalKernelConfig(
        f_1g=0.70,
        alpha_grp=-0.50,
        w_star_grp=3.5,
        sigma_lss_sq=0.11,
        p_1g_grid=w_1g,
        p_1g_weights=p_1g,
    )
    assert cfg_ts.resolved_group_regime == "tempered_stable"
    res_ts = evaluate_sightline_distribution(mu_2h, cfg_ts, d_lambda=0.05)
    assert res_ts.kernel_type == "cox_levy_lognormal"
    _assert_distribution_invariants(
        res_ts, expected_mean=mu_2h, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-6, mu3_rtol=1e-5
    )

    # Cross-check against canonical continuous formula w_eff,grp = (alpha_grp + 1) * w_star_grp
    w_a = np.asarray(w_1g, dtype=np.float64)
    p_a = np.asarray(p_1g, dtype=np.float64) / sum(p_1g)
    m1_1g = float(np.sum(w_a * p_a))
    m2_1g = float(np.sum((w_a**2) * p_a))
    mu_1g = cfg_ts.f_1g * mu_2h
    mu_grp = (1.0 - cfg_ts.f_1g) * mu_2h
    var_1h_cont = (mu_1g / m1_1g) * m2_1g + (cfg_ts.alpha_grp + 1.0) * cfg_ts.w_star_grp * mu_grp
    var_cont = var_1h_cont + cfg_ts.sigma_lss_sq * (mu_2h**2)
    assert res_ts.variance == pytest.approx(var_cont, rel=3e-3)

    # 2. Tempered-Gamma (canonical alpha_grp = +0.45 > 0) with Log-Normal LSS
    cfg_tg = CoxLevyLogNormalKernelConfig(
        f_1g=0.75,
        group_kernel_type="tempered_gamma",
        alpha_grp=0.45,
        w_star_grp=2.5,
        sigma_lss_sq=0.09,
    )
    assert cfg_tg.resolved_group_regime == "tempered_gamma"
    res_tg = evaluate_sightline_distribution(mu_2h, cfg_tg, d_lambda=0.05)
    _assert_distribution_invariants(
        res_tg, expected_mean=mu_2h, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-6, mu3_rtol=1e-5
    )

    # 3. Zero-LSS pure Levy limit (sigma_lss_sq = 0)
    cfg_no_lss = CoxLevyLogNormalKernelConfig(
        f_1g=0.70,
        alpha_grp=-0.50,
        w_star_grp=3.5,
        sigma_lss_sq=0.0,
        p_1g_grid=w_1g,
        p_1g_weights=p_1g,
    )
    res_no_lss = evaluate_sightline_distribution(mu_2h, cfg_no_lss, d_lambda=0.05)
    _assert_distribution_invariants(
        res_no_lss, expected_mean=mu_2h, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-7, mu3_rtol=1e-6
    )
    assert res_ts.variance - res_no_lss.variance == pytest.approx(
        cfg_ts.sigma_lss_sq * (mu_2h**2), rel=1e-10
    )


@pytest.mark.parametrize("alpha_grp", [-0.45, 0.50])
def test_cox_levy_upper_rank_truncation_w_max_grp(alpha_grp: float) -> None:
    """Upper rank truncation w_max_grp strictly lowers variance & tail while conserving mean."""
    mu_2h = 5.5
    cfg_untrunc = CoxLevyLogNormalKernelConfig(
        f_1g=0.65,
        alpha_grp=alpha_grp,
        w_star_grp=4.5,
        sigma_lss_sq=0.10,
        w_max_grp=None,
    )
    cfg_trunc = CoxLevyLogNormalKernelConfig(
        f_1g=0.65,
        alpha_grp=alpha_grp,
        w_star_grp=4.5,
        sigma_lss_sq=0.10,
        w_max_grp=6.0,
    )

    res_untrunc = evaluate_sightline_distribution(mu_2h, cfg_untrunc, d_lambda=0.05)
    res_trunc = evaluate_sightline_distribution(mu_2h, cfg_trunc, d_lambda=0.05)

    _assert_distribution_invariants(
        res_trunc, expected_mean=mu_2h, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-6, mu3_rtol=1e-5
    )
    assert res_trunc.mean == pytest.approx(mu_2h, rel=1e-10)
    assert res_trunc.variance < res_untrunc.variance
    assert res_trunc.third_central_moment < res_untrunc.third_central_moment
    assert float(res_trunc.exceedance_at(18.0)) < float(res_untrunc.exceedance_at(18.0))


def test_compound_negative_binomial_variants_and_exact_moments() -> None:
    """Verify Compound NB (tempered_gamma, schechter_beta, and Poisson limit) moments."""
    mu_2h = 5.16

    # 1. Deblended tempered_gamma
    cfg_deb = CompoundNegativeBinomialKernelConfig(
        f_1g=0.898,
        group_kernel_type="tempered_gamma",
        xi_hh_ww=0.0955,
        a_w=0.415,
        w_star=1.45,
    )
    res_deb = evaluate_sightline_distribution(mu_2h, cfg_deb, d_lambda=0.05)
    assert res_deb.kernel_type == "compound_negative_binomial"
    _assert_distribution_invariants(
        res_deb, expected_mean=mu_2h, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-7, mu3_rtol=1e-6
    )

    # 2. Raw projection Schechter x Beta
    cfg_raw = CompoundNegativeBinomialKernelConfig(
        f_1g=0.867,
        group_kernel_type="schechter_beta",
        xi_hh_ww=0.092,
        alpha_sch=-1.60,
        lambda_star_grp=11.7,
        lambda_min_grp=1.44,
        a_ap=0.318,
        b_ap=1.155,
    )
    res_raw = evaluate_sightline_distribution(4.49, cfg_raw, d_lambda=0.05)
    _assert_distribution_invariants(
        res_raw, expected_mean=4.49, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-7, mu3_rtol=1e-6
    )
    assert res_raw.variance > res_deb.variance

    # 3. Compound Poisson limit (xi_hh_ww = 0)
    cfg_cp = CompoundNegativeBinomialKernelConfig(
        f_1g=0.898,
        group_kernel_type="tempered_gamma",
        xi_hh_ww=0.0,
        a_w=0.415,
        w_star=1.45,
    )
    res_cp = evaluate_sightline_distribution(mu_2h, cfg_cp, d_lambda=0.05)
    _assert_distribution_invariants(
        res_cp, expected_mean=mu_2h, is_discrete_fft=True, mean_rtol=1e-9, var_rtol=1e-7, mu3_rtol=1e-6
    )
    assert res_deb.variance - res_cp.variance == pytest.approx(
        cfg_deb.xi_hh_ww * (mu_2h**2), rel=1e-10
    )


def test_offset_lognormal_empirical_and_cumulant_bridge() -> None:
    """Verify truncated offset log-normal exact moments and Dec 23 cumulant bridge."""
    mu_2h = 5.159
    cfg_emp = OffsetLogNormalKernelConfig(b_0=2.832, sigma_ln=0.331)
    res_emp = evaluate_sightline_distribution(mu_2h, cfg_emp, d_lambda=0.02)
    assert res_emp.kernel_type == "offset_lognormal"
    _assert_distribution_invariants(res_emp, expected_mean=mu_2h, is_discrete_fft=False)

    # Verify exact Dec 23 cumulant bridge formulas
    weff = 0.8842
    sigma_lss_sq = 0.0955
    cfg_bridge = offset_lognormal_from_cumulants(mu_2h, weff, sigma_lss_sq)
    assert cfg_bridge.b_0 == pytest.approx(weff / (2.0 * sigma_lss_sq), rel=1e-12)
    assert cfg_bridge.sigma_ln == pytest.approx(math.sqrt(math.log1p(sigma_lss_sq)), rel=1e-12)
    res_bridge = evaluate_sightline_distribution(mu_2h, cfg_bridge, d_lambda=0.02)
    _assert_distribution_invariants(res_bridge, expected_mean=mu_2h, is_discrete_fft=False)


def test_cumulant_bridge_matches_compound_nb_first_two_moments() -> None:
    """Zero-fit cumulant bridge reproduces Compound NB's first two moments accurately."""
    xi_hh_ww = 0.12
    cfg_cnb = CompoundNegativeBinomialKernelConfig(
        f_1g=0.90,
        group_kernel_type="tempered_gamma",
        xi_hh_ww=xi_hh_ww,
        a_w=0.45,
        w_star=1.40,
    )

    # Evaluate in the cluster sightline regime where b_0 / mu_2h is moderate
    mu_2h = 12.0
    res_cnb = evaluate_sightline_distribution(mu_2h, cfg_cnb, d_lambda=0.05)
    # Extract exact halo-multiplicity term w_eff_hod * V_sq / V = D_lambda - xi_hh_ww * mu_2h
    w_eff_vsq_over_v = res_cnb.dispersion_D_lambda - xi_hh_ww * mu_2h

    # Standard zero-fit Dec 23 bridge (b_0 = weff / (2 xi), sigma_0 = sqrt(ln(1 + xi)))
    cfg_oln_zero_fit = offset_lognormal_from_cumulants(mu_2h, w_eff_vsq_over_v, xi_hh_ww)
    res_oln_zero_fit = evaluate_sightline_distribution(mu_2h, cfg_oln_zero_fit, d_lambda=0.02)
    assert res_oln_zero_fit.mean == pytest.approx(res_cnb.mean, rel=1e-10)
    assert res_oln_zero_fit.variance == pytest.approx(res_cnb.variance, rel=0.06)

    # Exact variance-matched cumulant bridge mode matches even at low mu_2h = 5.16
    mu_lo = 5.16
    res_cnb_lo = evaluate_sightline_distribution(mu_lo, cfg_cnb, d_lambda=0.05)
    weff_lo = res_cnb_lo.dispersion_D_lambda - xi_hh_ww * mu_lo
    cfg_oln_vm = offset_lognormal_from_cumulants(
        mu_lo, weff_lo, xi_hh_ww, match_exact_variance=True
    )
    res_oln_vm = evaluate_sightline_distribution(mu_lo, cfg_oln_vm, d_lambda=0.02)
    assert res_oln_vm.mean == pytest.approx(res_cnb_lo.mean, rel=1e-10)
    assert res_oln_vm.variance == pytest.approx(res_cnb_lo.variance, rel=0.03)


def test_emg_and_exponential_variants_and_exact_moments() -> None:
    """Verify Costanzi-style exponential (with/without f_zero and lambda_0) and Grandis EMG."""
    mu_2h = 5.0

    # 1. Pure exponential (f_zero = 0, lambda_0 = 0)
    cfg_exp = EmgOrExponentialKernelConfig(variant="zero_inflated_exponential", f_zero=0.0)
    res_exp = evaluate_sightline_distribution(mu_2h, cfg_exp, d_lambda=0.02)
    assert res_exp.kernel_type == "emg_or_exponential"
    assert res_exp.variance == pytest.approx(mu_2h**2, rel=1e-12)
    assert res_exp.third_central_moment == pytest.approx(2.0 * (mu_2h**3), rel=1e-12)
    _assert_distribution_invariants(res_exp, expected_mean=mu_2h, is_discrete_fft=False)

    # 2. Zero-inflated exponential (f_zero = 0.25, lambda_0 = 0)
    cfg_zie = EmgOrExponentialKernelConfig(variant="zero_inflated_exponential", f_zero=0.25)
    res_zie = evaluate_sightline_distribution(mu_2h, cfg_zie, d_lambda=0.02)
    assert res_zie.zero_atom_mass == pytest.approx(0.25, abs=1e-12)
    assert res_zie.cdf[0] == pytest.approx(0.25, abs=1e-12)
    _assert_distribution_invariants(res_zie, expected_mean=mu_2h, is_discrete_fft=False)

    # 3. Tail-calibrated exponential with non-zero onset lambda_0 = 2.0
    cfg_tail = EmgOrExponentialKernelConfig(
        variant="zero_inflated_exponential", f_zero=0.10, lambda_0=2.0
    )
    res_tail = evaluate_sightline_distribution(mu_2h, cfg_tail, d_lambda=0.01)
    assert res_tail.mean == pytest.approx(mu_2h, rel=1e-12)
    # Check analytical exceedance at lambda = 5.0
    tau_expected = 1.0 / (mu_2h / 0.90 - 2.0)
    assert float(res_tail.exceedance_at(5.0)) == pytest.approx(
        0.90 * math.exp(-tau_expected * (5.0 - 2.0)), rel=1e-3
    )

    # 4. Grandis-style EMG (truncated at lambda_2h >= 0)
    cfg_emg = EmgOrExponentialKernelConfig(
        variant="emg", sigma_gauss=0.85, emg_exp_fraction=0.55, truncate_zero=True
    )
    res_emg = evaluate_sightline_distribution(mu_2h, cfg_emg, d_lambda=0.02)
    _assert_distribution_invariants(res_emg, expected_mean=mu_2h, is_discrete_fft=False)

    # 5. Untruncated Grandis EMG with mu_g >> sigma_g (analytical moments exact)
    cfg_emg_u = EmgOrExponentialKernelConfig(
        variant="emg", sigma_gauss=0.6, tau=0.4, truncate_zero=False
    )
    res_emg_u = evaluate_sightline_distribution(8.0, cfg_emg_u, d_lambda=0.02)
    assert res_emg_u.variance == pytest.approx(0.6**2 + (1.0 / 0.4) ** 2, rel=1e-12)
    assert res_emg_u.third_central_moment == pytest.approx(2.0 * (1.0 / 0.4) ** 3, rel=1e-12)
    _assert_distribution_invariants(res_emg_u, expected_mean=8.0, is_discrete_fft=False)


def test_polymorphic_interface_helpers_and_timing() -> None:
    """All 4 kernels run identically through evaluate_sightline_distribution and interpolation helpers."""
    reset_global_timings(enabled=True)
    mu_2h = 6.0
    configs: list[SightlineDistributionConfig | dict[str, Any]] = [
        {"kernel_type": "cox_levy_lognormal", "f_1g": 0.75, "alpha_grp": -0.50, "w_star_grp": 3.5},
        {"kernel_type": "compound_negative_binomial", "f_1g": 0.88, "xi_hh_ww": 0.095},
        offset_lognormal_from_cumulants(mu_2h, 0.90, 0.10),
        EmgOrExponentialKernelConfig(variant="emg", sigma_gauss=0.8, emg_exp_fraction=0.5),
    ]

    x_query = np.array([-1.0, 0.0, 2.0, 6.0, 12.0, 25.0], dtype=np.float64)
    for cfg in configs:
        res = evaluate_sightline_distribution(mu_2h, cfg, d_lambda=0.05, lambda_max=50.0)
        assert res.grid_lambda[-1] <= 50.0 + 1e-9
        assert res.mean == pytest.approx(mu_2h, rel=1e-10)
        t_vec = res.exceedance_at(x_query)
        p_vec = res.pdf_at(x_query)
        assert t_vec.shape == x_query.shape
        assert p_vec.shape == x_query.shape
        assert t_vec[0] == 1.0
        assert t_vec[1] == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.diff(t_vec) <= 1e-12)
        assert p_vec[0] == 0.0
        assert np.all(p_vec >= 0.0)
        assert float(res.exceedance_at(6.0)) == pytest.approx(float(t_vec[3]), abs=1e-12)
        assert float(res.pdf_at(6.0)) == pytest.approx(float(p_vec[3]), abs=1e-12)

    snap = snapshot_global_timings()
    timed_key = "redmapper_selfunc.selection.sightline_distributions.evaluate_sightline_distribution"
    assert timed_key in snap
    assert int(snap[timed_key]["calls"]) == 4
