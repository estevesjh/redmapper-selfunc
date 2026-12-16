"""Regression parity verification against verified Buzzard-QE v2.2 summary JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py

from validation.simulations.lensing_selection_excess import evaluate_lensing_selection_excess
from validation.simulations.richness_recovery import evaluate_richness_recovery


def check_reference_parity(
    output_dir: str | Path,
    truth_stack_npz: str | Path,
    reference_summary_json: str | Path,
    *,
    mode_key: str = "R3_default",
    dm_data_dir: str | Path | None = None,
    matched_cache_npz: str | Path | None = None,
    reference_wl_json: str | Path | None = None,
) -> dict[str, Any]:
    """Compare Output DataBlock metrics against the verified Buzzard summary JSON."""
    out = Path(output_dir)
    ref_sum = json.loads(Path(reference_summary_json).read_text(encoding="utf-8"))[mode_key]
    rec = evaluate_richness_recovery(out, truth_stack_npz)

    g_new = rec["All lob>=20"]
    g_ref = ref_sum["full_sky_groups"]["All lob>=20"]
    new_2c = g_new["deconv_2comp_pm"]
    ref_2c = g_ref["v6_2sln_pm"]

    fullsky_checks = {
        "N_lob_ge_20": {"new": g_new["N"], "ref": g_ref["N"], "diff": g_new["N"] - g_ref["N"]},
        "chi2_med": {
            "new": g_new["chi2_med"],
            "ref": g_ref["chi2_med"],
            "abs_diff": abs(g_new["chi2_med"] - g_ref["chi2_med"]),
        },
        "l1h_bias": {
            "new": new_2c["l1h_bias"],
            "ref": ref_2c["l1h_bias"],
            "abs_diff": abs(new_2c["l1h_bias"] - ref_2c["l1h_bias"]),
        },
        "l1h_rms": {
            "new": new_2c["l1h_rms"],
            "ref": ref_2c["l1h_rms"],
            "abs_diff": abs(new_2c["l1h_rms"] - ref_2c["l1h_rms"]),
        },
        "sig_log10M": {
            "new": new_2c["sig_log10M"],
            "ref": ref_2c["sig_log10M"],
            "abs_diff": abs(new_2c["sig_log10M"] - ref_2c["sig_log10M"]),
        },
        "l2h_r_corr": {
            "new": new_2c["l2h_r_corr"],
            "ref": ref_2c["l2h_r_corr"],
            "abs_diff": abs(new_2c["l2h_r_corr"] - ref_2c["l2h_r_corr"]),
        },
        "l2h_ks_draw": {
            "new": new_2c["l2h_ks_draw"],
            "ref": ref_2c["l2h_ks_draw"],
            "abs_diff": abs(new_2c["l2h_ks_draw"] - ref_2c["l2h_ks_draw"]),
        },
    }

    slice_checks: dict[str, Any] = {}
    ref_slices = {s["z_label"]: s for s in ref_sum["z_slices"]}
    with h5py.File(out / "selection_model.h5", "r") as f:
        g_cal = f["calibration_params"]
        for zl, rsl in ref_slices.items():
            if zl not in g_cal:
                continue
            sp_new = json.loads(str(g_cal[zl].attrs["sightline_params_json"]))
            xi_new = json.loads(str(g_cal[zl].attrs["xi_summary_json"]))
            sp_ref = rsl["sel_p"]
            xi_ref = rsl["xi_pred"]
            slice_checks[zl] = {
                "mu20_phys": {
                    "new": sp_new["mu20_phys"],
                    "ref": sp_ref["mu20_phys"],
                    "abs_diff": abs(sp_new["mu20_phys"] - sp_ref["mu20_phys"]),
                },
                "sig20": {
                    "new": sp_new["sigma_ln_lambda_2h_lambda20"],
                    "ref": sp_ref["sig20"],
                    "abs_diff": abs(sp_new["sigma_ln_lambda_2h_lambda20"] - sp_ref["sig20"]),
                },
                "eta_R_20": {
                    "new": xi_new["eta_R_20"],
                    "ref": xi_ref["eta_R_20"],
                    "abs_diff": abs(xi_new["eta_R_20"] - xi_ref["eta_R_20"]),
                },
                "corr_1h_2h_20": {
                    "new": xi_new["corr_1h_2h_20"],
                    "ref": xi_ref["r_12_20"],
                    "abs_diff": abs(xi_new["corr_1h_2h_20"] - xi_ref["r_12_20"]),
                },
            }

    wl_checks: dict[str, Any] = {}
    if dm_data_dir is not None and matched_cache_npz is not None:
        wl_new = evaluate_lensing_selection_excess(out, dm_data_dir, matched_cache_npz)
        wl_ref = json.loads(Path(reference_wl_json).read_text(encoding="utf-8")) if reference_wl_json else None
        for bi in range(4):
            bk = f"bin{bi}"
            new_row = wl_new["combined_z020_065"]["lam_1h_deconv"][bk]
            entry: dict[str, Any] = {
                "n_opt": new_row["n_opt"],
                "log10M_std": new_row["log10M_std"],
                "opt_2h_5_30": new_row["opt_regimes"]["2h_5p0_30p0"]["mean"],
                "opt_2h_err": new_row["opt_regimes"]["2h_5p0_30p0"]["err"],
            }
            if wl_ref is not None:
                ref_row = wl_ref["bsel"]["v6_x20_2sln_pm"]["combined_z020_065"][bk]
                entry["ref_opt_2h_5_30"] = ref_row["opt_regimes"]["2h_5p0_30p0"]["mean"]
                entry["abs_diff_opt_2h"] = abs(entry["opt_2h_5_30"] - entry["ref_opt_2h_5_30"])
            wl_checks[bk] = entry

    passed = (
        fullsky_checks["N_lob_ge_20"]["diff"] == 0
        and fullsky_checks["chi2_med"]["abs_diff"] < 0.005
        and fullsky_checks["l1h_bias"]["abs_diff"] < 0.002
        and fullsky_checks["sig_log10M"]["abs_diff"] < 0.002
    )
    return {
        "verdict": "PASS" if passed else "CHECK",
        "fullsky_lob_ge_20": fullsky_checks,
        "z_slices": slice_checks,
        "dm300_lensing": wl_checks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify parity against verified Buzzard summary JSON.")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("truth_stack_npz", type=Path)
    ap.add_argument("reference_summary_json", type=Path)
    ap.add_argument("--mode-key", default="R3_default")
    ap.add_argument("--dm-data-dir", type=Path, default=None)
    ap.add_argument("--matched-cache-npz", type=Path, default=None)
    ap.add_argument("--reference-wl-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = check_reference_parity(
        args.output_dir,
        args.truth_stack_npz,
        args.reference_summary_json,
        mode_key=args.mode_key,
        dm_data_dir=args.dm_data_dir,
        matched_cache_npz=args.matched_cache_npz,
        reference_wl_json=args.reference_wl_json,
    )
    text = json.dumps(res, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
