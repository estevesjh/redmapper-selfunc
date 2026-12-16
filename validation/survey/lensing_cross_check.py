"""Real-survey weak-lensing cross-check comparing DeltaSigma(R) binned by lam_ob vs lam_1h."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fitsio
import numpy as np


def compare_lensing_bins(
    cluster_catalog_fits: str | Path,
    shear_table_npz: str | Path,
    *,
    richness_edges: tuple[float, ...] = (20.0, 30.0, 45.0, 60.0, 200.0),
) -> dict[str, Any]:
    """Compare stacked tangential shear DeltaSigma(R) when binning by lam_ob vs lam_1h_mean.

    Args:
        cluster_catalog_fits: Path to ``cluster_catalog.fits`` from the Output DataBlock.
        shear_table_npz: NPZ with per-cluster ``cluster_id``, ``R_hiMpc``, ``DeltaSigma``, ``weight``.
        richness_edges: Richness bin edges.

    Returns:
        Dictionary of stacked DeltaSigma(R) profiles and outer-to-inner ratios per bin.
    """
    cat = fitsio.read(str(cluster_catalog_fits), ext=1)
    sh = np.load(shear_table_npz)
    cid_cat = np.asarray(cat["cluster_id"], dtype=np.int64)
    cid_sh = np.asarray(sh["cluster_id"], dtype=np.int64)
    order = np.argsort(cid_sh)
    cid_s = cid_sh[order]
    pos = np.searchsorted(cid_s, cid_cat)
    safe = np.minimum(pos, max(len(cid_s) - 1, 0))
    ok = (pos < len(cid_s)) & (cid_s[safe] == cid_cat)

    idx_sh = order[safe[ok]]
    ds_mat = np.asarray(sh["DeltaSigma"], dtype=np.float64)[idx_sh]
    wt_mat = np.asarray(sh["weight"], dtype=np.float64)[idx_sh]
    r_mid = np.asarray(sh["R_hiMpc"], dtype=np.float64)
    lob = np.asarray(cat["lam_ob"], dtype=np.float64)[ok]
    l1h = np.asarray(cat["lam_1h_mean"], dtype=np.float64)[ok]

    out: dict[str, Any] = {"R_hiMpc": r_mid.tolist(), "bins": {}}
    for lo, hi in zip(richness_edges[:-1], richness_edges[1:], strict=True):
        lbl = f"[{int(lo)},{int(hi)})"
        entry: dict[str, Any] = {}
        for key, vals in (("lam_ob", lob), ("lam_1h_mean", l1h)):
            m = (vals >= lo) & (vals < hi)
            if int(np.sum(m)) == 0:
                continue
            wsum = np.maximum(np.sum(wt_mat[m], axis=0), 1e-30)
            prof = np.sum(wt_mat[m] * ds_mat[m], axis=0) / wsum
            entry[key] = {"n_clusters": int(np.sum(m)), "DeltaSigma": prof.tolist()}
        out["bins"][lbl] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-survey weak-lensing cross-check.")
    ap.add_argument("cluster_catalog_fits", type=Path)
    ap.add_argument("shear_table_npz", type=Path)
    args = ap.parse_args()
    print(json.dumps(compare_lensing_bins(args.cluster_catalog_fits, args.shear_table_npz), indent=2))


if __name__ == "__main__":
    main()
