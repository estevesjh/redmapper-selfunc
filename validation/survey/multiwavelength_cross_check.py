"""Real-survey multiwavelength (SZ/X-ray/spec-z) cross-check on cluster_catalog.fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fitsio
import numpy as np
import smatch


def evaluate_multiwavelength_scatter(
    cluster_catalog_fits: str | Path,
    external_catalog_fits: str | Path,
    *,
    proxy_column: str = "Y_SZ",
    match_radius_arcmin: float = 2.0,
) -> dict[str, Any]:
    """Match ``cluster_catalog.fits`` to an external SZ/X-ray catalog via ``smatch`` and compare scatter."""
    opt = fitsio.read(str(cluster_catalog_fits), ext=1)
    ext = fitsio.read(str(external_catalog_fits), ext=1)
    ext_names = {c.lower(): c for c in ext.dtype.names}
    ra_ext = np.asarray(ext[ext_names.get("ra", "RA")], dtype=np.float64)
    dec_ext = np.asarray(ext[ext_names.get("dec", "DEC")], dtype=np.float64)
    proxy = np.asarray(ext[proxy_column], dtype=np.float64)

    ra_opt = np.asarray(opt["ra_deg"], dtype=np.float64)
    dec_opt = np.asarray(opt["dec_deg"], dtype=np.float64)
    m = smatch.match(ra_opt, dec_opt, match_radius_arcmin / 60.0, ra_ext, dec_ext, nside=2048, maxmatch=1)
    if len(m) < 20:
        return {"n_matched": int(len(m)), "status": "insufficient_matches"}

    i1 = m["i1"]
    i2 = m["i2"]
    y_val = proxy[i2]
    ok = np.isfinite(y_val) & (y_val > 0.0)
    log_y = np.log10(y_val[ok])

    def _scatter(richness: np.ndarray) -> float:
        x = np.log10(np.maximum(richness, 1.0))
        coef = np.polyfit(x, log_y, 1)
        return float(np.std(log_y - np.polyval(coef, x)))

    return {
        "n_matched": int(np.sum(ok)),
        "proxy_column": proxy_column,
        "sigma_log10_proxy_given_lam_ob": _scatter(np.asarray(opt["lam_ob"], dtype=np.float64)[i1][ok]),
        "sigma_log10_proxy_given_lam_1h": _scatter(np.asarray(opt["lam_1h_mean"], dtype=np.float64)[i1][ok]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-survey multiwavelength scatter cross-check.")
    ap.add_argument("cluster_catalog_fits", type=Path)
    ap.add_argument("external_catalog_fits", type=Path)
    ap.add_argument("--proxy-column", default="Y_SZ")
    args = ap.parse_args()
    print(
        json.dumps(
            evaluate_multiwavelength_scatter(
                args.cluster_catalog_fits, args.external_catalog_fits, proxy_column=args.proxy_column
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
