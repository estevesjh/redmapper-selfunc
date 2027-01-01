"""Automated blind-firewall, cosmology-invariance, and layer-acyclicity guardrails.

Enforces four non-negotiable architectural invariants across ``redmapper-selfunc``:

1. **AST / Static Source Firewall:** Zero simulation-truth identifiers appear as
   code symbols, field names, or runtime string literals anywhere inside
   ``src/redmapper_selfunc/{survey,cosmology,kernels,richness_field,selection}/``
   (strictly verifying all six new blind modules).
2. **Pydantic ``extra="forbid"`` Schema Rejection:** Every blind configuration
   and input schema rejects simulation-truth keywords with ``ValidationError``.
3. **Exact 0.0000 Cosmology-Drift Test (Cosmology-Free Modes):** Steps 1, 2, and
   3 in cosmology-free modes never touch ``CLensPy`` / ``get_cosmology_bundle``
   and produce bit-for-bit identical outputs under ``Delta S_8 = +/- 15%``.
4. **Layer-Acyclicity Import Guard:** Strict directed layer hierarchy:
   ``utils`` <- Layer 1 (``cosmology``) <- Layer 2 (``survey``, ``kernels``)
   <- Layer 3 (``selection``) <- ``richness_field`` <- ``drivers``.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

import redmapper_selfunc.cosmology.background as bg_mod
import redmapper_selfunc.kernels.correlation_models as corr_mod
import redmapper_selfunc.selection.neighbor_overlap as ov_mod
import redmapper_selfunc.selection.random_sky_calibration as rsc_mod
import redmapper_selfunc.selection.single_galaxy_jump_kernel as sgj_mod
from redmapper_selfunc.kernels.correlation_models import (
    CosmologyDependentCorrelationConfig,
    ExpPLCorrelationConfig,
    LineOfSightWindowConfig,
    MeasuredRichnessBiasConfig,
    PowerLawRichnessBiasConfig,
    TwoCompEmpiricalCorrelationConfig,
    evaluate_xi_3d_hiMpc,
    evaluate_xi_cluster_lambda_2h,
    evaluate_xi_lambda_lambda_lss,
    predict_mean_sightline_richness,
)
from redmapper_selfunc.selection.neighbor_overlap import (
    ExpPLClusteringParams,
    NeighborOverlapConfig,
    compute_neighbor_overlap_loss_distribution,
)
from redmapper_selfunc.selection.random_sky_calibration import (
    CosmologyDependentLssConfig,
    CosmologyFreeExpPLConfig,
    RandomSkyCalibrationConfig,
    RandomSkySightlineSample,
    calibrate_random_sky_cox_levy,
    extrapolate_disjoint_pair_lss_variance,
)
from redmapper_selfunc.selection.sightline_distributions import (
    CompoundNegativeBinomialKernelConfig,
    CoxLevyLogNormalKernelConfig,
    EmgOrExponentialKernelConfig,
    OffsetLogNormalKernelConfig,
    SightlineDistributionConfig,
    parse_sightline_distribution_config,
)
from redmapper_selfunc.selection.single_galaxy_jump_kernel import (
    SingleGalaxyJumpConfig,
    SingleGalaxyJumpDistribution,
)
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchConfig,
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
)
from redmapper_selfunc.utils.run_config import CosmologyConfig

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "redmapper_selfunc"

FORBIDDEN_TRUTH_IDENTIFIERS: tuple[str, ...] = (
    "halo_uid",
    "M200m_true",
    "lam_tr_true",
    "z_cos",
    "is_cen",
    "V24_FROZEN_JSON",
    "target_hod_mor",
    "painted_halos_truth",
)

FORBIDDEN_TRUTH_KWARGS: tuple[str, ...] = (
    "M200m",
    "halo_uid",
    "lam_tr_true",
    "z_cos",
    "lam_1h_true",
)

BLIND_SUBPACKAGES: tuple[str, ...] = (
    "survey",
    "cosmology",
    "kernels",
    "richness_field",
    "selection",
)

REQUIRED_NEW_BLIND_MODULES: tuple[str, ...] = (
    "selection/single_galaxy_jump_kernel.py",
    "selection/random_sky_calibration.py",
    "kernels/correlation_models.py",
    "selection/sightline_distributions.py",
    "survey/color_coordinate.py",
    "selection/neighbor_overlap.py",
)


# ---------------------------------------------------------------------------
# 1. AST / Static Source Firewall
# ---------------------------------------------------------------------------


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return ``id(...)`` of ``ast.Constant`` nodes that are module/class/function docstrings."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _scan_ast_for_forbidden_tokens(
    source: str,
    forbidden_tokens: tuple[str, ...],
    *,
    filename: str = "<memory>",
) -> list[str]:
    """Scan Python AST for forbidden symbols, field names, or runtime string literals."""
    tree = ast.parse(source, filename=filename)
    docstring_ids = _collect_docstring_node_ids(tree)
    forbidden_lower = tuple((tok, tok.lower()) for tok in forbidden_tokens)
    violations: list[str] = []

    def _check_text(kind: str, text: str | None, lineno: int) -> None:
        if not text:
            return
        text_low = text.lower()
        for tok, tok_low in forbidden_lower:
            if tok in text or tok_low in text_low:
                violations.append(f"{filename}:{lineno}: forbidden {kind} matching '{tok}' -> {text!r}")

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Name):
            _check_text("symbol", node.id, lineno)
        elif isinstance(node, ast.Attribute):
            _check_text("attribute", node.attr, lineno)
        elif isinstance(node, ast.ClassDef):
            _check_text("class name", node.name, lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_text("function name", node.name, lineno)
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                _check_text("argument name", arg.arg, getattr(arg, "lineno", lineno))
        elif isinstance(node, ast.keyword):
            _check_text("keyword argument", node.arg, lineno)
        elif isinstance(node, ast.alias):
            _check_text("import symbol", node.name, lineno)
            _check_text("import alias", node.asname, lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstring_ids:
                _check_text("string literal", node.value, lineno)

    return violations


def test_ast_static_source_firewall_blocks_simulation_truth_identifiers() -> None:
    """No simulation-truth identifiers may appear in code, fields, or string literals."""
    scanned_paths: list[Path] = []
    for subpkg in BLIND_SUBPACKAGES:
        pkg_dir = SRC_ROOT / subpkg
        assert pkg_dir.is_dir(), f"Missing expected subpackage directory: {pkg_dir}"
        scanned_paths.extend(sorted(pkg_dir.rglob("*.py")))

    scanned_rel = {p.relative_to(SRC_ROOT).as_posix() for p in scanned_paths}
    for req in REQUIRED_NEW_BLIND_MODULES:
        assert req in scanned_rel, f"Required blind module missing from firewall scan: {req}"

    all_violations: list[str] = []
    for py_path in scanned_paths:
        rel = py_path.relative_to(SRC_ROOT).as_posix()
        src_text = py_path.read_text(encoding="utf-8")
        all_violations.extend(
            _scan_ast_for_forbidden_tokens(src_text, FORBIDDEN_TRUTH_IDENTIFIERS, filename=rel)
        )

    assert all_violations == [], "Simulation-truth firewall violations:\n" + "\n".join(all_violations)


def test_ast_firewall_detector_catches_planted_truth_symbols_and_literals() -> None:
    """Self-test ensuring the AST firewall catches symbols, fields, and string literals."""
    planted = (
        '"""Docstring mentioning halo_uid is allowed."""\n'
        "def bad_fn(z_cos: float) -> str:\n"
        '    path = "painted_halos_truth.fits"\n'
        "    return path\n"
    )
    hits = _scan_ast_for_forbidden_tokens(planted, FORBIDDEN_TRUTH_IDENTIFIERS, filename="planted.py")
    assert len(hits) == 2
    assert any("z_cos" in h for h in hits)
    assert any("painted_halos_truth" in h for h in hits)


# ---------------------------------------------------------------------------
# 2. Pydantic extra="forbid" Schema Rejection
# ---------------------------------------------------------------------------


def _blind_schema_factories() -> list[tuple[str, Any, dict[str, Any]]]:
    """Return ``(label, schema_or_validator, minimal_valid_kwargs)`` for all blind schemas."""
    z_arr = np.linspace(0.20, 0.31, 20, dtype=np.float64)
    lam_arr = np.linspace(1.0, 5.0, 20, dtype=np.float64)

    return [
        (
            "RandomSkySightlineSample",
            RandomSkySightlineSample,
            {
                "lambda_cut": 20.0,
                "z_min": 0.20,
                "z_max": 0.32,
                "z_rnd": z_arr,
                "lambda_rnd": lam_arr,
            },
        ),
        ("SingleGalaxyJumpConfig", SingleGalaxyJumpConfig, {}),
        ("CosmologyDependentLssConfig", CosmologyDependentLssConfig, {}),
        ("CosmologyFreeExpPLConfig", CosmologyFreeExpPLConfig, {}),
        ("RandomSkyCalibrationConfig", RandomSkyCalibrationConfig, {}),
        ("LineOfSightWindowConfig", LineOfSightWindowConfig, {}),
        ("MeasuredRichnessBiasConfig", MeasuredRichnessBiasConfig, {"b_bar_lambda": 1.6}),
        ("PowerLawRichnessBiasConfig", PowerLawRichnessBiasConfig, {"b_piv": 1.6}),
        ("CosmologyDependentCorrelationConfig", CosmologyDependentCorrelationConfig, {}),
        ("ExpPLCorrelationConfig", ExpPLCorrelationConfig, {"amplitude": 0.45}),
        ("TwoCompEmpiricalCorrelationConfig", TwoCompEmpiricalCorrelationConfig, {"amplitude_2h": 0.45}),
        ("CoxLevyLogNormalKernelConfig", CoxLevyLogNormalKernelConfig, {}),
        ("CompoundNegativeBinomialKernelConfig", CompoundNegativeBinomialKernelConfig, {}),
        ("OffsetLogNormalKernelConfig", OffsetLogNormalKernelConfig, {}),
        ("EmgOrExponentialKernelConfig", EmgOrExponentialKernelConfig, {}),
        ("ColorStretchConfig", ColorStretchConfig, {}),
        ("PhotoZColorStretchConfig", PhotoZColorStretchConfig, {}),
        ("NeighborOverlapConfig", NeighborOverlapConfig, {}),
        ("ExpPLClusteringParams", ExpPLClusteringParams, {}),
    ]


@pytest.mark.parametrize(
    ("schema_name", "schema_cls", "base_kwargs"),
    _blind_schema_factories(),
    ids=[item[0] for item in _blind_schema_factories()],
)
@pytest.mark.parametrize("truth_key", FORBIDDEN_TRUTH_KWARGS)
def test_blind_schemas_forbid_simulation_truth_keywords(
    schema_name: str,
    schema_cls: Any,
    base_kwargs: dict[str, Any],
    truth_key: str,
) -> None:
    """Every blind Pydantic schema must reject simulation-truth kwargs via extra='forbid'."""
    payload = dict(base_kwargs)
    payload[truth_key] = 1.0
    adapter: TypeAdapter[Any] = TypeAdapter(schema_cls)
    with pytest.raises(ValidationError):
        adapter.validate_python(payload)


@pytest.mark.parametrize(
    "kernel_payload",
    [
        {"kernel_type": "cox_levy_lognormal"},
        {"kernel_type": "compound_negative_binomial"},
        {"kernel_type": "offset_lognormal"},
        {"kernel_type": "emg_or_exponential"},
    ],
    ids=["cox_levy", "compound_nb", "offset_ln", "emg_exp"],
)
@pytest.mark.parametrize("truth_key", FORBIDDEN_TRUTH_KWARGS)
def test_sightline_union_parser_forbids_simulation_truth_keywords(
    kernel_payload: dict[str, Any],
    truth_key: str,
) -> None:
    """Discriminated union ``SightlineDistributionConfig`` rejects simulation-truth keys."""
    payload = dict(kernel_payload)
    payload[truth_key] = 42.0
    with pytest.raises(ValidationError):
        parse_sightline_distribution_config(payload)
    adapter: TypeAdapter[SightlineDistributionConfig] = TypeAdapter(SightlineDistributionConfig)
    with pytest.raises(ValidationError):
        adapter.validate_python(payload)


# ---------------------------------------------------------------------------
# 3. Exact 0.0000 Cosmology-Drift Test (Cosmology-Free Modes)
# ---------------------------------------------------------------------------


class _PoisonCosmologyBundle:
    """Sentinel cosmology object representing a trial cosmology that explodes if touched."""

    def __init__(self, config: CosmologyConfig) -> None:
        self._trial_config = config

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(
            f"Cosmology-free mode touched CosmologyBundle.{name} "
            f"(trial sigma_8={self._trial_config.sigma_8:.4f}, Omega_m0={self._trial_config.Omega_m0:.4f})"
        )


def _block_all_cosmology_and_clenspy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatch get_cosmology_bundle and CLensPy entry points to raise AssertionError."""

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Cosmology-free mode must never invoke CLensPy or get_cosmology_bundle")

    monkeypatch.setattr(bg_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(bg_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(rsc_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(rsc_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(corr_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(corr_mod, "cosmology_bundle_from_astropy", _forbid)
    monkeypatch.setattr(sgj_mod, "get_cosmology_bundle", _forbid)
    monkeypatch.setattr(ov_mod, "TinkerMassFunction", _forbid)
    monkeypatch.setattr(ov_mod, "TwoHaloTerm", _forbid)
    monkeypatch.setattr(ov_mod, "duffy08", _forbid)

    import clenspy.cosmology as cl_cosmo
    import clenspy.cosmology.concentration as cl_conc
    import clenspy.halo as cl_halo

    monkeypatch.setattr(cl_cosmo, "TinkerMassFunction", _forbid)
    monkeypatch.setattr(cl_conc, "duffy08", _forbid)
    monkeypatch.setattr(cl_halo, "TwoHaloTerm", _forbid)


def _trial_cosmologies_pm15pct_s8() -> tuple[CosmologyConfig, CosmologyConfig]:
    """Build two trial flat-LCDM cosmologies differing by Delta S_8 = +/- 15%."""
    c_lo = CosmologyConfig(H0=70.0, Omega_m0=0.26, Omega_b0=0.048, sigma_8=0.81 * 0.85, n_s=0.96)
    c_hi = CosmologyConfig(H0=70.0, Omega_m0=0.34, Omega_b0=0.048, sigma_8=0.81 * 1.15, n_s=0.96)
    s8_lo = c_lo.sigma_8 * math.sqrt(c_lo.Omega_m0 / 0.3)
    s8_hi = c_hi.sigma_8 * math.sqrt(c_hi.Omega_m0 / 0.3)
    assert (s8_hi - s8_lo) / (0.5 * (s8_hi + s8_lo)) > 0.30
    return c_lo, c_hi


def _synthetic_jump_dist() -> SingleGalaxyJumpDistribution:
    """Build a deterministic blind single-galaxy jump distribution without CLensPy."""
    dw = 0.05
    w_grid = np.arange(int(round(1.0 / dw)) + 2, dtype=np.float64) * dw
    p = np.zeros_like(w_grid)
    pos = (w_grid > 0.0) & (w_grid <= 0.96)
    p[pos] = np.power(w_grid[pos], -0.35) * np.power(1.0 - w_grid[pos], 1.1)
    p /= float(np.sum(p))
    m1 = float(np.sum(p * w_grid))
    m2 = float(np.sum(p * (w_grid**2)))
    m3 = float(np.sum(p * (w_grid**3)))
    z_nodes = np.linspace(0.21, 0.31, 6, dtype=np.float64)
    return SingleGalaxyJumpDistribution(
        lambda_cut=20.0,
        R_cut_hiMpc=0.7247796636776955,
        z_lo=0.20,
        z_hi=0.32,
        dw=dw,
        w_grid=w_grid,
        p_1g_pmf=p,
        mean_w=m1,
        mean_w2=m2,
        mean_w3=m3,
        w_eff_1g=m2 / m1,
        m3_over_m1_1g=m3 / m1,
        n_bkg_expected=7.5,
        z_nodes=z_nodes,
        mean_lambda_by_znode=np.full_like(z_nodes, 3.0),
    )


def _synthetic_color_coord() -> ColorStretchCoordinate:
    """Build a deterministic standalone Fisher color-stretch coordinate."""
    z_grid = np.linspace(0.10, 0.80, 141, dtype=np.float64)
    sigma_c = 0.015 + 0.020 * (z_grid - 0.10)
    return ColorStretchCoordinate.from_arrays(z_grid, sigma_c, z_ref=0.10)


def test_exact_zero_cosmology_drift_step1_cosmology_free_exppl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 1 CosmologyFreeExpPLConfig has bit-for-bit 0.0000 drift under Delta S_8 = +/-15%."""
    _block_all_cosmology_and_clenspy(monkeypatch)
    c_lo, c_hi = _trial_cosmologies_pm15pct_s8()

    rng = np.random.default_rng(12345)
    n = 600
    z_rnd = rng.uniform(0.20, 0.32, size=n)
    lss_shared = rng.lognormal(mean=-0.05, sigma=math.sqrt(0.10), size=n)
    lam_rnd = rng.gamma(shape=3.0, scale=1.0, size=n) * lss_shared
    lam_pair = rng.gamma(shape=3.0, scale=1.0, size=n) * (0.35 * lss_shared + 0.65)
    sample = RandomSkySightlineSample(
        lambda_cut=20.0,
        z_min=0.20,
        z_max=0.32,
        z_rnd=z_rnd,
        lambda_rnd=lam_rnd,
        lambda_rnd_pair=lam_pair,
        r_cal_over_rcut=2.6,
    )
    jump_dist = _synthetic_jump_dist()

    lss_results = []
    cal_results = []
    for _trial_cosmo in (c_lo, c_hi):
        lss_cfg = CosmologyFreeExpPLConfig(
            r0_hiMpc=10.0,
            gamma=1.63,
            r_cut_hiMpc=60.0,
            n_mc_pairs=4000,
            n_pi_nodes=32,
        )
        lss_res = extrapolate_disjoint_pair_lss_variance(sample, lss_cfg)
        cal_cfg = RandomSkyCalibrationConfig(
            lss=lss_cfg,
            n_fft=1024,
            use_z_mixing=False,
            maxiter=60,
        )
        cal_res = calibrate_random_sky_cox_levy(sample, jump_dist, config=cal_cfg)
        lss_results.append(lss_res)
        cal_results.append(cal_res)

    r0, r1 = lss_results
    assert r0.b_bar_lambda is None and r1.b_bar_lambda is None
    assert r0.alpha_lss == r1.alpha_lss
    assert r0.var_lss == r1.var_lss
    assert r0.sigma_lss_sq == r1.sigma_lss_sq

    k0, k1 = cal_results
    assert k0.f_1g == k1.f_1g
    assert k0.alpha_grp == k1.alpha_grp
    assert k0.w_star_grp == k1.w_star_grp
    assert k0.sigma_lss_sq == k1.sigma_lss_sq
    assert np.array_equal(k0.pmf_model, k1.pmf_model)
    assert k0.neg_log_likelihood == k1.neg_log_likelihood
    assert k0.ks_stat == k1.ks_stat


def test_exact_zero_cosmology_drift_step2_exppl_and_twocomp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 2 ExpPL & TwoComp backends have bit-for-bit 0.0000 drift under Delta S_8 = +/-15%."""
    _block_all_cosmology_and_clenspy(monkeypatch)
    c_lo, c_hi = _trial_cosmologies_pm15pct_s8()
    poison_lo: Any = _PoisonCosmologyBundle(c_lo)
    poison_hi: Any = _PoisonCosmologyBundle(c_hi)

    r_3d = np.array([0.8, 2.0, 5.0, 15.0], dtype=np.float64)
    r_perp = np.array([0.0, 1.2, 2.5, 5.0], dtype=np.float64)
    pi_sep = np.zeros_like(r_perp)
    los = LineOfSightWindowConfig.gaussian(sigma_pi_hiMpc=85.0)

    configs: tuple[ExpPLCorrelationConfig | TwoCompEmpiricalCorrelationConfig, ...] = (
        ExpPLCorrelationConfig(amplitude=0.42, gamma=1.65, r_0_hiMpc=10.0, r_cut_hiMpc=60.0, los_window=los),
        TwoCompEmpiricalCorrelationConfig(
            amplitude_2h=0.42,
            amplitude_1h=1.8,
            r_1h_hiMpc=0.45,
            gamma=1.65,
            r_0_hiMpc=10.0,
            r_cut_hiMpc=60.0,
            los_window=los,
        ),
    )

    for cfg in configs:
        xi3d_lo = evaluate_xi_3d_hiMpc(r_3d, 0.42, cfg, component="total", cosmo_bundle=poison_lo)
        xi3d_hi = evaluate_xi_3d_hiMpc(r_3d, 0.42, cfg, component="total", cosmo_bundle=poison_hi)
        assert np.array_equal(xi3d_lo, xi3d_hi)

        xill_lo = evaluate_xi_lambda_lambda_lss(
            r_perp, pi_sep, 1.0, 0.42, cfg, cosmo_bundle=poison_lo, n_pi=24, n_u=16, n_phi=16
        )
        xill_hi = evaluate_xi_lambda_lambda_lss(
            r_perp, pi_sep, 1.0, 0.42, cfg, cosmo_bundle=poison_hi, n_pi=24, n_u=16, n_phi=16
        )
        assert np.array_equal(xill_lo, xill_hi)

        xicl_lo = evaluate_xi_cluster_lambda_2h(
            r_perp, pi_sep, 1.0, 0.42, cfg, R_excl_hiMpc=1.1, cosmo_bundle=poison_lo, n_pi=24, n_r=16
        )
        xicl_hi = evaluate_xi_cluster_lambda_2h(
            r_perp, pi_sep, 1.0, 0.42, cfg, R_excl_hiMpc=1.1, cosmo_bundle=poison_hi, n_pi=24, n_r=16
        )
        assert np.array_equal(xicl_lo, xicl_hi)

        mu_lo = predict_mean_sightline_richness(
            lambda_rnd=3.2,
            R_cut_hiMpc=1.0,
            z_eff=0.42,
            model_cfg=cfg,
            R_excl_hiMpc=1.1,
            xi_ring_obs=0.45,
            R_ring_hiMpc=(2.0, 3.0),
            include_exclusion_cavity=True,
            cosmo_bundle=poison_lo,
        )
        mu_hi = predict_mean_sightline_richness(
            lambda_rnd=3.2,
            R_cut_hiMpc=1.0,
            z_eff=0.42,
            model_cfg=cfg,
            R_excl_hiMpc=1.1,
            xi_ring_obs=0.45,
            R_ring_hiMpc=(2.0, 3.0),
            include_exclusion_cavity=True,
            cosmo_bundle=poison_hi,
        )
        assert mu_lo.mu_2h == mu_hi.mu_2h
        assert mu_lo.xi_cluster_lambda_0 == mu_hi.xi_cluster_lambda_0
        assert mu_lo.transfer_ratio == mu_hi.transfer_ratio
        assert mu_lo.I_ex_0 == mu_hi.I_ex_0


def test_exact_zero_cosmology_drift_step3_neighbor_overlap_exppl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 3 NeighborOverlapConfig(clustering_mode='cosmology_free_exppl') has 0.0000 drift."""
    _block_all_cosmology_and_clenspy(monkeypatch)
    c_lo, c_hi = _trial_cosmologies_pm15pct_s8()
    poison_lo: Any = _PoisonCosmologyBundle(c_lo)
    poison_hi: Any = _PoisonCosmologyBundle(c_hi)

    color_coord = _synthetic_color_coord()
    lam_hosts = np.array([15.0, 30.0, 60.0], dtype=np.float64)

    def _phi_obs(lam: np.ndarray) -> np.ndarray:
        lam_a = np.asarray(lam, dtype=np.float64)
        return 1.8e-4 * np.power(lam_a / 20.0, -1.85) * np.exp(-lam_a / 65.0)

    exppl = ExpPLClusteringParams(amplitude=0.55, gamma=1.80, r_piv_hiMpc=10.0, r_cut_hiMpc=60.0)

    for mode in ("percolation", "pass2"):
        cfg = NeighborOverlapConfig(
            mode=mode,
            clustering_mode="cosmology_free_exppl",
            n_fft=256,
            n_rb_bins=6,
            n_ds_bins=6,
            n_color_quad_1d=6,
        )
        res_lo = compute_neighbor_overlap_loss_distribution(
            z=0.42,
            lambda_host_grid=lam_hosts,
            phi_obs_dndlnlam_dV=_phi_obs,
            color_coord=color_coord,
            config=cfg,
            exppl_params=exppl,
            cosmology_bundle=poison_lo,
        )
        res_hi = compute_neighbor_overlap_loss_distribution(
            z=0.42,
            lambda_host_grid=lam_hosts,
            phi_obs_dndlnlam_dV=_phi_obs,
            color_coord=color_coord,
            config=cfg,
            exppl_params=exppl,
            cosmology_bundle=poison_hi,
        )
        assert np.array_equal(res_lo.pmf_1h, res_hi.pmf_1h)
        assert np.array_equal(res_lo.pmf_2h_cross, res_hi.pmf_2h_cross)
        assert np.array_equal(res_lo.Q_2h_mean, res_hi.Q_2h_mean)
        assert np.array_equal(res_lo.mean_loss_1h, res_hi.mean_loss_1h)
        assert np.array_equal(res_lo.bcg_mask_completeness, res_hi.bcg_mask_completeness)
        assert np.array_equal(res_lo.r_self_pass2, res_hi.r_self_pass2)


# ---------------------------------------------------------------------------
# 4. Layer-Acyclicity Import Guard
# ---------------------------------------------------------------------------


def _resolve_internal_import_targets(py_path: Path) -> set[str]:
    """Return top-level ``redmapper_selfunc.<subpkg>`` targets imported by ``py_path``."""
    rel = py_path.relative_to(SRC_ROOT)
    pkg_parts = list(rel.parts[:-1])
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel.as_posix())
    targets: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "redmapper_selfunc" and len(parts) >= 2:
                    targets.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                # Relative import resolved against package hierarchy.
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
                mod_parts = node.module.split(".") if node.module else []
                full = base + mod_parts
                if full:
                    targets.add(full[0])
            elif node.module:
                parts = node.module.split(".")
                if parts[0] == "redmapper_selfunc":
                    if len(parts) >= 2:
                        targets.add(parts[1])
                    else:
                        for alias in node.names:
                            targets.add(alias.name)
    return targets


def test_layer_acyclicity_import_guard() -> None:
    """Enforce strict unidirectional imports across package architecture layers."""
    forbidden_by_layer: dict[str, set[str]] = {
        "utils": {"cosmology", "survey", "kernels", "selection", "richness_field", "drivers", "cli"},
        "cosmology": {"survey", "kernels", "selection", "richness_field", "drivers", "cli"},
        "survey": {"selection", "richness_field", "drivers", "cli"},
        "kernels": {"selection", "richness_field", "drivers", "cli"},
        "selection": {"richness_field", "drivers", "cli"},
    }

    violations: list[str] = []
    subpkg_edges: dict[str, set[str]] = {}

    for py_path in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_path.relative_to(SRC_ROOT)
        if len(rel.parts) < 2:
            continue
        src_pkg = rel.parts[0]
        targets = _resolve_internal_import_targets(py_path)
        subpkg_edges.setdefault(src_pkg, set()).update(t for t in targets if t != src_pkg)

        disallowed = forbidden_by_layer.get(src_pkg, set())
        bad = sorted(targets & disallowed)
        if bad:
            violations.append(f"{rel.as_posix()} imports forbidden layer(s): {bad}")

    assert violations == [], "Layer-acyclicity import violations:\n" + "\n".join(violations)

    # Also verify full subpackage import graph is strictly a DAG (zero cycles).
    visited: dict[str, int] = {}

    def _has_cycle(node: str) -> bool:
        visited[node] = 1
        for nxt in sorted(subpkg_edges.get(node, set())):
            state = visited.get(nxt, 0)
            if state == 1 or (state == 0 and _has_cycle(nxt)):
                return True
        visited[node] = 2
        return False

    for pkg in sorted(subpkg_edges):
        if visited.get(pkg, 0) == 0:
            assert not _has_cycle(pkg), f"Cycle detected in subpackage import graph at {pkg!r}"
