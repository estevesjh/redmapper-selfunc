"""Real-survey blind internal consistency diagnostics from the Output DataBlock.

Reads ``selection_model.h5`` and ``cluster_catalog.fits`` only (zero truth labels)
and evaluates per-cluster profile chi-squared distribution, stacked orthogonal
pulls, optimizer convergence, background scaling stability, and isolated vs.
neighboring cluster consistency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fitsio
import h5py
import numpy as np
from scipy import stats


def _kde_mode(c2: np.ndarray) -> float:
    sub = c2[np.isfinite(c2) & (c2 > 0.05) & (c2 < 4.0)]
    if len(sub) < 30:
        return float(np.median(c2))
    if len(sub) > 12_000:
        sub = sub[:: max(len(sub) // 12_000, 1)]
    kde = stats.gaussian_kde(sub)
    gx = np.linspace(0.2, 2.2, 400)
    return float(gx[int(np.argmax(kde(gx)))])


def evaluate_internal_consistency(output_dir: str | Path) -> dict[str, Any]:
    """Compute blind internal-consistency metrics from an Estimator Output DataBlock."""
    out = Path(output_dir)
    cat = fitsio.read(str(out / "cluster_catalog.fits"), ext=1)
    c2 = np.asarray(cat["chi2_profile"], dtype=np.float64)
    lob = np.asarray(cat["lam_ob"], dtype=np.float64)
    l1h = np.asarray(cat["lam_1h_mean"], dtype=np.float64)
    nn = np.asarray(cat["n_neighbors"], dtype=np.int64)
    f1h = np.asarray(cat["f_1h_mean"], dtype=np.float64)
    z_labels = np.asarray([s.decode() if isinstance(s, bytes) else str(s) for s in cat["z_label"]])

    groups = [
        ("all_lob_ge_5", np.ones(len(lob), dtype=bool)),
        ("all_lob_ge_10", lob >= 10.0),
        ("all_lob_ge_20", lob >= 20.0),
        ("isolated_lob_ge_20", (lob >= 20.0) & (nn == 0)),
        ("neighbor_lob_ge_20", (lob >= 20.0) & (nn >= 1)),
    ]
    group_metrics: dict[str, Any] = {}
    for name, mask in groups:
        if int(np.sum(mask)) < 20:
            continue
        c2_m = c2[mask]
        group_metrics[name] = {
            "n_clusters": int(np.sum(mask)),
            "chi2_mode": _kde_mode(c2_m),
            "chi2_median": float(np.median(c2_m)),
            "chi2_mean": float(np.mean(c2_m)),
            "frac_chi2_gt_2": float(np.mean(c2_m > 2.0)),
            "mean_f_1h": float(np.mean(f1h[mask])),
            "mean_lam_1h": float(np.mean(l1h[mask])),
            "frac_nonpositive_lam_1h": float(np.mean(l1h[mask] <= 0.0)),
        }

    slice_metrics: dict[str, Any] = {}
    with h5py.File(out / "selection_model.h5", "r") as f:
        g_cal = f["calibration_params"]
        for zl in sorted(g_cal.keys()):
            grp = g_cal[zl]
            xi_s = json.loads(str(grp.attrs["xi_summary_json"]))
            b_bg = json.loads(str(grp.attrs["b_bg_stack_json"]))
            mz = (z_labels == zl) & (lob >= 20.0)
            slice_metrics[zl] = {
                "opt_success": bool(grp.attrs["opt_success"]),
                "opt_nit": int(grp.attrs["opt_nit"]),
                "chi2_red_stack": float(grp.attrs["chi2_red_stack"]),
                "eta_R_20": float(xi_s.get("eta_R_20", float("nan"))),
                "corr_1h_2h_20": float(xi_s.get("corr_1h_2h_20", float("nan"))),
                "D_lam_20": float(xi_s.get("D_lam_20", float("nan"))),
                "b_bg_20_30": float(b_bg.get("[20,30)", {}).get("b_bg", 1.0)),
                "chi2_median_lob_ge_20": float(np.median(c2[mz])) if np.any(mz) else float("nan"),
                "n_lob_ge_20": int(np.sum(mz)),
            }

    all_ok = all(m["opt_success"] for m in slice_metrics.values())
    c2_med_20 = group_metrics.get("all_lob_ge_20", {}).get("chi2_median", float("nan"))
    verdict = "PASS" if (all_ok and 0.85 <= c2_med_20 <= 1.15) else "WARN"
    return {
        "verdict": verdict,
        "output_dir": str(out),
        "groups": group_metrics,
        "z_slices": slice_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind real-survey internal consistency check.")
    ap.add_argument("output_dir", type=Path, help="Estimator Output DataBlock directory.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()
    res = evaluate_internal_consistency(args.output_dir)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
