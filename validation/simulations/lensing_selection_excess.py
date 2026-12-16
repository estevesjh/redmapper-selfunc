"""DM300 dark-matter weak-lensing selection excess check DeltaSigma_opt(R) / DeltaSigma_0(R).

Evaluates the stacked tangential-shear selection ratio on Buzzard-QE v2.2 DM300
particle stacks comparing binning by observed lam_ob, deconvolved lam_1h_mean,
and true lam_1h against mass-matched baseline halos.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import fitsio
import numpy as np

H_BUZZ = 0.70
RP_MIN, RP_MAX = 0.0323, 30.0
NB = 15
RP_EDGES = np.exp(np.linspace(np.log(RP_MIN), np.log(RP_MAX), NB + 1))
RP_MID = np.sqrt(RP_EDGES[:-1] * RP_EDGES[1:])
IN0_A = math.pi * RP_MIN ** 2 * 1e12
ANN_A = math.pi * (RP_EDGES[1:] ** 2 - RP_EDGES[:-1] ** 2) * 1e12
HALF_A = math.pi * (RP_MID ** 2 - RP_EDGES[:-1] ** 2) * 1e12
DISK_MID_A = math.pi * RP_MID ** 2 * 1e12
IP300 = 4
N_JK = 40
DIRECT_EDGES = [20.0, 30.0, 45.0, 60.0, 200.0]
BIN_LABELS = ["[20,30)", "[30,45)", "[45,60)", "[60,200)"]


def _stack_arrays(d: Any, prefix: str, ip: int = IP300) -> dict[str, np.ndarray]:
    return {
        "m": d[f"{prefix}_m_cyl15"][:, ip].astype(np.float64),
        "m0": d[f"{prefix}_m_cyl_in0"][:, ip].astype(np.float64),
        "mh": d[f"{prefix}_m_cyl_half"][:, ip].astype(np.float64),
        "f": d[f"{prefix}_fmask15"].astype(np.float64),
        "f0": d[f"{prefix}_fmask_in0"].astype(np.float64),
        "fh": d[f"{prefix}_fmask_half"].astype(np.float64),
    }


def _patch_sums(st: dict[str, np.ndarray], sel: np.ndarray, w: Any, jk: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    jj = jk[sel]
    ww = w if np.ndim(w) else np.full(int(sel.sum()), float(w))
    for k, a in st.items():
        a_s = a[sel]
        wa = ww[:, None] * a_s if a_s.ndim == 2 else ww * a_s
        s = np.zeros((N_JK,) + wa.shape[1:], dtype=np.float64)
        np.add.at(s, jj, wa)
        out[k] = s
    return out


def _profiles(s: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    sig = s["m"] / np.maximum(s["f"] * ANN_A, 1e-30)
    s0 = s["m0"] / np.maximum(s["f0"] * IN0_A, 1e-30)
    sh = s["mh"] / np.maximum(s["fh"] * HALF_A, 1e-30)
    m_lo = s0[..., None] * IN0_A + np.concatenate(
        [np.zeros(sig.shape[:-1] + (1,)), np.cumsum(sig[..., :-1] * ANN_A[:-1], axis=-1)], axis=-1
    )
    sbar = (m_lo + sh * HALF_A) / DISK_MID_A
    return sig, sbar - sig


def _total_and_loo(ps: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    tot = {k: v.sum(axis=0) for k, v in ps.items()}
    loo = {k: tot[k][None] - v for k, v in ps.items()}
    return tot, loo


def _random_weights(z_t: np.ndarray, w_t: np.ndarray, z_r: np.ndarray, dz: float = 0.015) -> np.ndarray:
    lo, hi = float(z_t.min()) - 1e-6, float(z_t.max()) + 1e-6
    ed = np.arange(lo, hi + dz, dz)
    ct, _ = np.histogram(z_t, bins=ed, weights=w_t)
    cr, _ = np.histogram(z_r, bins=ed)
    ib = np.searchsorted(ed, z_r, side="right") - 1
    inside = (ib >= 0) & (ib < len(ct))
    w = np.zeros(len(z_r), dtype=np.float64)
    w[inside] = ct[ib[inside]] / np.maximum(cr[ib[inside]], 1)
    return w


def _excess(
    st: dict[str, np.ndarray],
    sel: np.ndarray,
    w: Any,
    jk: np.ndarray,
    z: np.ndarray,
    rnd: dict[str, np.ndarray],
    z_r: np.ndarray,
    jk_r: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    wt = w if np.ndim(w) else np.full(int(sel.sum()), float(w))
    wr = _random_weights(z[sel], wt, z_r)
    keep_r = wr > 0
    c_tot, c_loo = _total_and_loo(_patch_sums(st, sel, w, jk))
    r_tot, r_loo = _total_and_loo(_patch_sums(rnd, keep_r, wr[keep_r], jk_r))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tag, a, b in (("full", c_tot, r_tot), ("jk", c_loo, r_loo)):
        s_c, ds_c = _profiles(a)
        s_r, ds_r = _profiles(b)
        out[tag] = (s_c - s_r, ds_c - ds_r)
    return out


def _jk_err(jkr: np.ndarray) -> np.ndarray:
    d = jkr - jkr.mean(axis=0, keepdims=True)
    return np.sqrt((N_JK - 1.0) / N_JK * np.sum(d * d, axis=0))


def _cell_index(ln_m: np.ndarray, z: np.ndarray, grid: np.ndarray) -> np.ndarray:
    m0, z0, dlnm, dz, nm = grid
    return np.floor((z - z0) / dz).astype(np.int64) * int(nm) + np.floor((ln_m - m0) / dlnm).astype(np.int64)


def evaluate_lensing_selection_excess(
    output_dir: str | Path,
    dm_data_dir: str | Path,
    matched_cache_npz: str | Path,
    *,
    n_fullsky_clusters: int | None = None,
) -> dict[str, Any]:
    """Compute DM300 DeltaSigma_opt(R) / DeltaSigma_0(R) for lam_ob, lam_1h_mean, and true lam_1h."""
    t0 = time.perf_counter()
    out = Path(output_dir)
    dm_dir = Path(dm_data_dir)
    cat = fitsio.read(str(out / "cluster_catalog.fits"), ext=1)
    cache = np.load(matched_cache_npz)

    dm_to_fs = cache["dm_to_fs"].astype(np.int64)
    opt_ok = cache["opt_ok"].astype(bool)
    host_ok = cache["host_ok"].astype(bool)
    valid_map = dm_to_fs >= 0
    max_idx = max(int(dm_to_fs.max()) + 1, int(cat["cluster_idx"].max()) + 1)
    if n_fullsky_clusters is not None:
        max_idx = max(max_idx, n_fullsky_clusters)

    l1h_full = np.full(max_idx, np.nan, dtype=np.float64)
    hyb_full = np.full(max_idx, np.nan, dtype=np.float64)
    cidx = np.asarray(cat["cluster_idx"], dtype=np.int64)
    l1h_full[cidx] = np.asarray(cat["lam_1h_mean"], dtype=np.float64)
    hyb_full[cidx] = np.asarray(cat["lam_1h_hyb_mean"], dtype=np.float64)

    idx_safe = np.maximum(dm_to_fs, 0)
    obs_dm = {
        "lam_ob": cache["obs_lam_ob"].astype(np.float64),
        "lam_1h_deconv": np.where(valid_map, l1h_full[idx_safe], np.nan),
        "lam_1h_hyb": np.where(valid_map, hyb_full[idx_safe], np.nan),
        "lam_1h_true": cache["obs_Truth_lam1h"].astype(np.float64),
    }

    cl = np.load(dm_dir / "dm_stacks_buzzard_qe_v22.npz")
    ref = np.load(dm_dir / "dm_stacks_reference_wu22_qe_v22.npz")
    rr = [
        np.load(dm_dir / "dm_stacks_randoms_qe_v22.npz"),
        np.load(dm_dir / "dm_stacks_randoms_zwide_qe_v22.npz"),
    ]
    zl = cl["z_lambda"].astype(np.float64)
    zc = cl["z_cos"].astype(np.float64)
    ln_m = np.log(cl["m200m"].astype(np.float64))
    log10_m = np.log10(cl["m200m"].astype(np.float64))
    jk_c = cl["jk"].astype(np.int64)

    st_opt = _stack_arrays(cl, "opt_zlam", IP300)
    st_host = _stack_arrays(cl, "host3d", IP300)
    st_ref = _stack_arrays(ref, "ref", IP300)
    rnd = {k: np.concatenate([_stack_arrays(r, "rand", IP300)[k] for r in rr]) for k in st_ref}
    z_r = np.concatenate([r["z"] for r in rr]).astype(np.float64)
    jk_r = np.concatenate([r["jk"] for r in rr]).astype(np.int64)

    grid = ref["grid"]
    cell_cl = _cell_index(ln_m, zc, grid)
    cell_ref = ref["cell"].astype(np.int64)
    ref_ids, ref_nuse = ref["cell_ids"].astype(np.int64), ref["cell_nuse"].astype(np.int64)
    pos_ref = np.searchsorted(ref_ids, cell_ref)
    z_ref = ref["z_cos"].astype(np.float64)
    jk_ref = ref["jk"].astype(np.int64)

    def _compute_row(inbin: np.ndarray) -> dict[str, Any]:
        sel0 = inbin & opt_ok
        z_mean = float(zl[sel0].mean())
        r_com = RP_MID * H_BUZZ * (1.0 + z_mean)
        row: dict[str, Any] = {
            "n_opt": int(sel0.sum()),
            "z_mean": z_mean,
            "log10M_mean": float(log10_m[sel0].mean()),
            "log10M_std": float(log10_m[sel0].std()),
        }
        for var, st, zz, ok_mask in (("opt", st_opt, zl, opt_ok), ("host", st_host, zc, host_ok)):
            sel = inbin & ok_mask
            nsel_c = np.bincount(np.searchsorted(ref_ids, cell_cl[sel]), minlength=len(ref_ids))
            w_ref = nsel_c[pos_ref] / ref_nuse[pos_ref]
            use = w_ref > 0
            num = _excess(st, sel, 1.0, jk_c, zz, rnd, z_r, jk_r)
            den = _excess(st_ref, use, w_ref[use], jk_ref, z_ref, rnd, z_r, jk_r)
            rat = num["full"][1] / den["full"][1]
            rat_jk = num["jk"][1] / den["jk"][1]
            err = _jk_err(rat_jk)
            regs: dict[str, dict[str, float]] = {}
            for rname, rlo, rhi in (
                ("1h_0p2_1p0", 0.2, 1.0),
                ("trans_1p0_5p0", 1.0, 5.0),
                ("2h_5p0_30p0", 5.0, 30.0),
            ):
                rm = (r_com >= rlo) & (r_com < rhi) & (RP_MID >= 0.12)
                if np.any(rm):
                    w_iv = 1.0 / np.maximum(err[rm] ** 2, 1e-12)
                    w_iv /= w_iv.sum()
                    regs[rname] = {
                        "mean": float(np.sum(w_iv * rat[rm])),
                        "err": float(_jk_err(np.sum(w_iv[None, :] * rat_jk[:, rm], axis=1))),
                    }
            row[f"{var}_regimes"] = regs
        return row

    res: dict[str, Any] = {"runtime_s": 0.0, "combined_z020_065": {}}
    for name, vals in obs_dm.items():
        mz_c = (zl >= 0.20) & (zl < 0.65) & np.isfinite(vals)
        res["combined_z020_065"][name] = {
            f"bin{bi}": _compute_row(mz_c & (vals >= DIRECT_EDGES[bi]) & (vals < DIRECT_EDGES[bi + 1]))
            for bi in range(4)
        }
    res["runtime_s"] = float(time.perf_counter() - t0)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="DM300 weak-lensing selection excess check.")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("dm_data_dir", type=Path)
    ap.add_argument("matched_cache_npz", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_lensing_selection_excess(args.output_dir, args.dm_data_dir, args.matched_cache_npz)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
