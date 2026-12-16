"""YAML + INI configuration loaders, variable interpolation, and manifest hashing."""

from __future__ import annotations

import configparser
import dataclasses
import hashlib
import os
import re
from pathlib import Path
from typing import Any

import yaml

from redmapper_selfunc.utils.model_parameters import (
    CalibrationPriors,
    CovarianceParams,
    DomainBounds,
    MemberInferenceParams,
    ModelParameter,
    OptimizerParams,
    PercolationParams,
    PhysicsAssumptions,
    QuadratureParams,
    RadialProfileParams,
    RichnessCorrelationParams,
    RichnessFunctionParams,
    SelectionModelParams,
    SightlineProjectionParams,
)
from redmapper_selfunc.utils.run_config import AnalysisConfig

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_DOT_RE = re.compile(r"\$\{([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*)\}")


def _lookup_dotted(root: dict[str, Any], key_path: str) -> str | None:
    cur: Any = root
    for part in key_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return str(cur)


def _interpolate_string(val: str, root: dict[str, Any]) -> str:
    # 1. Expand ${ENV:-default}
    def _sub_env(match: re.Match[str]) -> str:
        var = match.group(1)
        default = match.group(2)
        if var in os.environ:
            return os.environ[var]
        if default is not None:
            return default
        # Might be a local reference like ${work_dir}
        return match.group(0)

    out = _ENV_RE.sub(_sub_env, val)
    # 2. Expand ${section.key} or ${paths.key} or ${work_dir}
    for _ in range(5):
        changed = False

        def _sub_dot(match: re.Match[str]) -> str:
            nonlocal changed
            expr = match.group(1)
            found = _lookup_dotted(root, expr)
            if found is None and "paths" in root and isinstance(root["paths"], dict) and expr in root["paths"]:
                found = str(root["paths"][expr])
            if found is not None and found != match.group(0):
                changed = True
                return found
            return match.group(0)

        out = _DOT_RE.sub(_sub_dot, out)
        if not changed:
            break
    return out


def _interpolate_tree(obj: Any, root: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        return _interpolate_string(obj, root)
    if isinstance(obj, list):
        return [_interpolate_tree(x, root) for x in obj]
    if isinstance(obj, dict):
        return {k: _interpolate_tree(v, root) for k, v in obj.items()}
    return obj


def _parse_bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "t", "on"):
        return True
    if low in ("false", "0", "no", "f", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_model_parameter(sec: configparser.SectionProxy, name: str) -> ModelParameter:
    parts = [p.strip() for p in sec[name].split(",")]
    if len(parts) not in (4, 6):
        raise ValueError(
            f"Parameter {name!r} must have 4 or 6 comma-separated fields "
            f"(init, lo, hi, fixed [, prior_mean, prior_sigma]), got {sec[name]!r}"
        )
    init = float(parts[0])
    lo = float(parts[1])
    hi = float(parts[2])
    fixed = _parse_bool(parts[3])
    prior_mean = float(parts[4]) if len(parts) == 6 else None
    prior_sigma = float(parts[5]) if len(parts) == 6 else None
    scale_raw = sec.get(f"{name}.scale", "linear").strip().lower()
    if scale_raw not in ("linear", "log"):
        raise ValueError(f"Invalid scale {scale_raw!r} for {name!r}")
    return ModelParameter(
        init=init,
        lo=lo,
        hi=hi,
        fixed=fixed,
        scale="log" if scale_raw == "log" else "linear",
        prior_mean=prior_mean,
        prior_sigma=prior_sigma,
    )


def _section_to_kwargs(
    sec: configparser.SectionProxy,
    dc_type: type[Any],
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(dc_type):
        if f.name not in sec:
            continue
        raw = sec[f.name]
        ann = str(f.type)
        if "bool" in ann:
            kwargs[f.name] = _parse_bool(raw)
        elif "int" in ann:
            kwargs[f.name] = int(raw.strip())
        elif "float" in ann:
            kwargs[f.name] = float(raw.strip())
        else:
            kwargs[f.name] = raw.strip()
    return kwargs


def _parse_ini_to_params(cp: configparser.ConfigParser) -> SelectionModelParams:
    def _req(section: str) -> configparser.SectionProxy:
        if section not in cp:
            raise KeyError(f"Missing required INI section [{section}]")
        return cp[section]

    s_prof = _req("radial_richness_profile")
    s_sch = _req("richness_function")
    s_sel = _req("sightline_projection")

    return SelectionModelParams(
        physics_assumptions=PhysicsAssumptions(**_section_to_kwargs(_req("physics_assumptions"), PhysicsAssumptions)),
        radial_richness_profile=RadialProfileParams(
            r_s_lambda20_hiMpc=_parse_model_parameter(s_prof, "r_s_lambda20_hiMpc"),
            beta_r_s=_parse_model_parameter(s_prof, "beta_r_s"),
            r_t_lambda20_hiMpc=_parse_model_parameter(s_prof, "r_t_lambda20_hiMpc"),
            alpha_einasto=_parse_model_parameter(s_prof, "alpha_einasto"),
            f_mis=_parse_model_parameter(s_prof, "f_mis"),
            tau_mis=_parse_model_parameter(s_prof, "tau_mis"),
            logit_f_blue_mid=_parse_model_parameter(s_prof, "logit_f_blue_mid"),
            logit_f_red_mid=_parse_model_parameter(s_prof, "logit_f_red_mid"),
            logit_f_far_wing=_parse_model_parameter(s_prof, "logit_f_far_wing"),
            p_perc=_parse_model_parameter(s_prof, "p_perc"),
            sigma_profile_shape=_parse_model_parameter(s_prof, "sigma_profile_shape"),
        ),
        richness_function=RichnessFunctionParams(
            lambda_star=_parse_model_parameter(s_sch, "lambda_star"),
            alpha_schechter=_parse_model_parameter(s_sch, "alpha_schechter"),
        ),
        sightline_projection=SightlineProjectionParams(
            lambda_lss_lambda20=_parse_model_parameter(s_sel, "lambda_lss_lambda20"),
            beta_mu_2h=_parse_model_parameter(s_sel, "beta_mu_2h"),
            sigma_ln_lambda_2h_lambda20=_parse_model_parameter(s_sel, "sigma_ln_lambda_2h_lambda20"),
            gamma_sigma_2h=_parse_model_parameter(s_sel, "gamma_sigma_2h"),
            beta_local_env=_parse_model_parameter(s_sel, "beta_local_env"),
        ),
        percolation=PercolationParams(**_section_to_kwargs(_req("percolation"), PercolationParams)),
        richness_correlation_1h_2h=RichnessCorrelationParams(
            **_section_to_kwargs(_req("richness_correlation_1h_2h"), RichnessCorrelationParams)
        ),
        covariance=CovarianceParams(**_section_to_kwargs(_req("covariance"), CovarianceParams)),
        calibration_priors=CalibrationPriors(**_section_to_kwargs(_req("calibration_priors"), CalibrationPriors)),
        domain_bounds=DomainBounds(**_section_to_kwargs(_req("domain_bounds"), DomainBounds)),
        member_richness_inference=MemberInferenceParams(
            **_section_to_kwargs(_req("member_richness_inference"), MemberInferenceParams)
        ),
        optimizer=OptimizerParams(**_section_to_kwargs(_req("optimizer"), OptimizerParams)),
        quadrature=QuadratureParams(**_section_to_kwargs(_req("quadrature"), QuadratureParams)),
    )


def load_selection_model_params(
    ini_path: str | Path,
    *,
    base_ini_path: str | Path | None = None,
) -> SelectionModelParams:
    """Load a ``SelectionModelParams`` from an INI file, optionally overlaying a base INI.

    Args:
        ini_path: Path to the primary or overlay INI file.
        base_ini_path: Optional base INI file whose defaults are overlaid by ``ini_path``.

    Returns:
        Validated ``SelectionModelParams`` instance.
    """
    cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cp.optionxform = str  # type: ignore[assignment]
    if base_ini_path is not None:
        base_p = Path(base_ini_path)
        if not base_p.exists():
            raise FileNotFoundError(f"Base INI file not found: {base_p}")
        cp.read(base_p, encoding="utf-8")
    target = Path(ini_path)
    if not target.exists():
        raise FileNotFoundError(f"Selection model INI file not found: {target}")
    cp.read(target, encoding="utf-8")
    return _parse_ini_to_params(cp)


def _resolve_params_ini_path(yaml_path: Path, params_ini: str) -> Path:
    cand = Path(params_ini)
    if cand.is_absolute() or cand.exists():
        return cand
    rel_to_yaml = yaml_path.parent / cand
    if rel_to_yaml.exists():
        return rel_to_yaml
    # Walk up to repo root if configs/ relative
    for parent in yaml_path.parents:
        trial = parent / cand
        if trial.exists():
            return trial
    return cand


def load_analysis_config(
    yaml_path: str | Path,
    *,
    params_ini_override: str | Path | None = None,
    base_ini_path: str | Path | None = None,
) -> tuple[AnalysisConfig, SelectionModelParams]:
    """Load and validate both the YAML run config and its linked INI parameter file.

    Args:
        yaml_path: Path to the survey run YAML configuration.
        params_ini_override: Optional INI file overriding ``run.params_ini``.
        base_ini_path: Optional base INI file when ``params_ini_override`` is a partial variant.

    Returns:
        Tuple ``(analysis_config, selection_model_params)``.
    """
    yp = Path(yaml_path).resolve()
    if not yp.exists():
        raise FileNotFoundError(f"YAML configuration not found: {yp}")
    raw_text = yp.read_text(encoding="utf-8")
    raw_dict = yaml.safe_load(raw_text)
    if not isinstance(raw_dict, dict):
        raise ValueError(f"YAML root must be a mapping in {yp}")
    resolved = _interpolate_tree(raw_dict, raw_dict)
    # Second pass after paths.work_dir is resolved
    resolved = _interpolate_tree(resolved, resolved)
    cfg = AnalysisConfig(**resolved)

    ini_str = str(params_ini_override) if params_ini_override is not None else cfg.run.params_ini
    ini_path = _resolve_params_ini_path(yp, ini_str)
    if base_ini_path is None and params_ini_override is not None:
        # Allow partial model_variants/*.ini files to overlay the config's default INI
        default_ini = _resolve_params_ini_path(yp, cfg.run.params_ini)
        if default_ini.exists() and default_ini.resolve() != ini_path.resolve():
            base_ini_path = default_ini
    params = load_selection_model_params(ini_path, base_ini_path=base_ini_path)
    return cfg, params


def file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    p = Path(path)
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def serialize_params_to_ini(params: SelectionModelParams) -> str:
    """Serialize a resolved ``SelectionModelParams`` to canonical INI text."""
    lines: list[str] = []

    def _fmt_param(name: str, p: ModelParameter) -> None:
        fixed_str = "true" if p.fixed else "false"
        if p.prior_mean is not None and p.prior_sigma is not None:
            lines.append(
                f"{name} = {p.init}, {p.lo}, {p.hi}, {fixed_str}, {p.prior_mean}, {p.prior_sigma}"
            )
        else:
            lines.append(f"{name} = {p.init}, {p.lo}, {p.hi}, {fixed_str}")
        if p.scale == "log":
            lines.append(f"{name}.scale = log")

    for section_field in dataclasses.fields(params):
        sec_obj = getattr(params, section_field.name)
        lines.append(f"[{section_field.name}]")
        for f in dataclasses.fields(sec_obj):
            val = getattr(sec_obj, f.name)
            if isinstance(val, ModelParameter):
                _fmt_param(f.name, val)
            elif isinstance(val, bool):
                lines.append(f"{f.name} = {'true' if val else 'false'}")
            else:
                lines.append(f"{f.name} = {val}")
        lines.append("")
    return "\n".join(lines)


def write_resolved_configs(
    out_dir: str | Path,
    cfg: AnalysisConfig,
    params: SelectionModelParams,
) -> tuple[Path, Path]:
    """Write ``resolved_config.yaml`` and ``resolved_params.ini`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    yaml_out = out / "resolved_config.yaml"
    ini_out = out / "resolved_params.ini"
    yaml_out.write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False), encoding="utf-8")
    ini_out.write_text(serialize_params_to_ini(params), encoding="utf-8")
    return yaml_out, ini_out
