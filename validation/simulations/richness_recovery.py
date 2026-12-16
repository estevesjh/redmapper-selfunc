"""Simulation truth recovery metrics joining external mock truth to ``cluster_catalog.fits``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fitsio
import numpy as np
from scipy.stats import ks_2samp


def evaluate_richness_recovery(
    output_dir: str | Path,
    truth_stack_npz: str | Path,
) -> dict[str, Any]:
    """Compare blind ``cluster_catalog.fits`` estimates against withheld Buzzard truth columns."""
    out = Path(output_dir)
    cat = fitsio.read(str(out / "cluster_catalog.fits"), ext=1)
    truth = np.load(truth_stack_npz)

    cidx = np.asarray(cat["cluster_idx"], dtype=np.int64)
    lo = np.asarray(cat["lam_ob"], dtype=np.float64)
    c2 = np.asarray(cat["chi2_profile"], dtype=np.float64)
    nn = np.asarray(cat["n_neighbors"], dtype=np.int64)
    lt = np.asarray(truth["lam_1h"], dtype=np.float64)[cidx]
    uid = np.asarray(truth["host_uid"], dtype=np.int64)[cidx]
    m2 = np.asarray(truth["h_m200m"], dtype=np.float64)[cidx]
    l2_true = np.maximum(lo - lt, 0.0)
    m_tr = (uid >= 0) & (lt > 0.0) & (lo >= lt)

    def _stats_for_est(gm: np.ndarray, lh: np.ndarray, ld: np.ndarray | None) -> dict[str, Any]:
        g_tr = gm & m_tr
        if int(np.sum(g_tr)) < 15:
            return {}
        err_1h = (lh[g_tr] - lt[g_tr]) / np.maximum(lt[g_tr], 1.0)
        l1_bias = float(np.mean(lh[g_tr]) / np.mean(lt[g_tr]) - 1.0)
        l1_rms = float(np.sqrt(np.mean((lh[g_tr] - lt[g_tr]) ** 2)) / np.mean(lt[g_tr]))
        l2_est = np.maximum(lo[g_tr] - lh[g_tr], 0.0)
        l2_t = l2_true[g_tr]
        l2_r_corr = (
            float(np.corrcoef(l2_est, l2_t)[0, 1])
            if np.std(l2_est) > 1e-6 and np.std(l2_t) > 1e-6
            else 0.0
        )
        ks_2h = (
            float(ks_2samp(np.maximum(lo[g_tr] - ld[g_tr], 0.0), l2_t).statistic)
            if ld is not None
            else float("nan")
        )
        hm = gm & (m2 > 0.0) & np.isfinite(m2)
        sig_m = float("nan")
        if int(np.sum(hm)) >= 30:
            lm = np.log10(m2[hm])
            xl = np.log10(np.maximum(lh[hm], 1.0))
            sig_m = float(np.std(lm - np.polyval(np.polyfit(xl, lm, 1), xl)))
        return {
            "N_tr": int(np.sum(g_tr)),
            "l1h_bias": l1_bias,
            "l1h_med_bias": float(np.median(err_1h)),
            "l1h_rms": l1_rms,
            "l2h_r_corr": l2_r_corr,
            "l2h_ks_draw": ks_2h,
            "sig_log10M": sig_m,
        }

    groups = [
        ("All lob>=5", np.ones(len(lo), dtype=bool)),
        ("All lob>=10", lo >= 10.0),
        ("All lob>=20", lo >= 20.0),
        ("Iso lob>=20", (lo >= 20.0) & (nn == 0)),
        ("Bld lob>=20", (lo >= 20.0) & (nn >= 1)),
    ]

    lh_2comp = np.asarray(cat["lam_1h_mean"], dtype=np.float64)
    ld_2comp = np.asarray(cat["lam_1h_draw"], dtype=np.float64)
    lh_hyb = np.asarray(cat["lam_1h_hyb_mean"], dtype=np.float64)
    ld_hyb = np.asarray(cat["lam_1h_hyb_draw"], dtype=np.float64)
    lh_freq = np.asarray(cat["lam_1h_freq"], dtype=np.float64)

    summary: dict[str, Any] = {}
    for gname, gm in groups:
        if int(np.sum(gm)) < 20:
            continue
        hm = gm & (m2 > 0.0) & np.isfinite(m2)
        hm_tr = hm & m_tr
        sig_m_ob = (
            float(
                np.std(
                    np.log10(m2[hm])
                    - np.polyval(
                        np.polyfit(np.log10(np.maximum(lo[hm], 1.0)), np.log10(m2[hm]), 1),
                        np.log10(np.maximum(lo[hm], 1.0)),
                    )
                )
            )
            if int(np.sum(hm)) >= 30
            else float("nan")
        )
        sig_m_1h = (
            float(
                np.std(
                    np.log10(m2[hm_tr])
                    - np.polyval(
                        np.polyfit(np.log10(np.maximum(lt[hm_tr], 1.0)), np.log10(m2[hm_tr]), 1),
                        np.log10(np.maximum(lt[hm_tr], 1.0)),
                    )
                )
            )
            if int(np.sum(hm_tr)) >= 30
            else float("nan")
        )
        summary[gname] = {
            "N": int(np.sum(gm)),
            "chi2_med": float(np.median(c2[gm])),
            "chi2_mean": float(np.mean(c2[gm])),
            "chi2_gt2": float(np.mean(c2[gm] > 2.0)),
            "sig_log10M_lob": sig_m_ob,
            "sig_log10M_l1h_true": sig_m_1h,
            "deconv_2comp_pm": _stats_for_est(gm, lh_2comp, ld_2comp),
            "hyb_pm": _stats_for_est(gm, lh_hyb, ld_hyb),
            "freq": _stats_for_est(gm, lh_freq, None),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulation truth richness-recovery evaluation.")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("truth_stack_npz", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_richness_recovery(args.output_dir, args.truth_stack_npz)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
