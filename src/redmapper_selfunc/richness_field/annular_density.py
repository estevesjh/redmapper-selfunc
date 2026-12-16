"""44-cell (x <= 20) blind sky-tile richness-density measurement using smatch ONLY.

Strictly blind: reads only observed cluster/galaxy coordinates, redshifts,
magnitudes, and sky masks. Accumulates numerically stable Chan/Welford centered
second moments for random sightlines so full-sky pooling has zero cancellation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import fitsio
import hpgeom as hpg
import numpy as np
import smatch
from numpy.typing import NDArray

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.survey.aperture import R_lambda_hiMpc
from redmapper_selfunc.survey.footprint_mask import (
    compute_annular_fracgood,
    lookup_zmask,
    sample_unit_sphere_randoms_tile,
    smatch_nside_for_radius,
)
from redmapper_selfunc.survey.red_sequence import (
    color_offset_to_band,
    des_y3_mstar_z,
    interp_color_coord,
    load_color_coord_table,
)
from redmapper_selfunc.utils.data_products import SkyTileRichnessStack
from redmapper_selfunc.utils.io import write_sky_tile_hdf5
from redmapper_selfunc.utils.run_config import AnalysisConfig
from redmapper_selfunc.utils.timing import reset_global_timings, snapshot_global_timings, timed

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _nfw_rad_weight(x: FloatArray) -> FloatArray:
    """Smooth redMaPPer-like projected NFW radial filter weight on x = R / R_lambda in [0, 1]."""
    xc = np.clip(x, 0.05, 1.0)
    return 1.0 / (xc * (1.0 + 3.0 * xc) + 0.15)


@timed
def measure_annular_field_cells(
    c_ra_deg: FloatArray,
    c_dec_deg: FloatArray,
    c_z: FloatArray,
    c_s: FloatArray,
    c_chi_hiMpc: FloatArray,
    c_rlam_hiMpc: FloatArray,
    c_lam: FloatArray,
    area_eff: FloatArray,
    fg_cen: FloatArray,
    g_ra_deg: FloatArray,
    g_dec_deg: FloatArray,
    g_mz: FloatArray,
    g_sg: FloatArray,
    g_split: IntArray,
    *,
    x_edges: FloatArray,
    ds_widths: FloatArray,
    R_min_hiMpc: float = 0.20,
    R_max_hiMpc: float = 30.00,
    compute_ab: bool = False,
) -> dict[str, FloatArray]:
    """Measure strictly blind 44-cell surface densities and central aperture richness via ``smatch``."""
    n_cls = len(c_ra_deg)
    n_rings = len(x_edges) - 1
    n_dsb = len(ds_widths)
    n_cell = n_rings * n_dsb

    surf_tot: FloatArray = np.zeros((n_cls, n_cell), dtype=np.float64)
    lam_rm: FloatArray = np.zeros(n_cls, dtype=np.float64)
    n_ap_unw: FloatArray = np.zeros(n_cls, dtype=np.float64)
    surf_a: FloatArray | None = np.zeros((n_cls, n_cell), dtype=np.float64) if compute_ab else None
    surf_b: FloatArray | None = np.zeros((n_cls, n_cell), dtype=np.float64) if compute_ab else None
    lam_rm_a: FloatArray | None = np.zeros(n_cls, dtype=np.float64) if compute_ab else None
    lam_rm_b: FloatArray | None = np.zeros(n_cls, dtype=np.float64) if compute_ab else None

    if n_cls == 0:
        out: dict[str, FloatArray] = {"surf_tot": surf_tot, "lam_rm": lam_rm, "n_ap_unw": n_ap_unw}
        if compute_ab and surf_a is not None and surf_b is not None and lam_rm_a is not None and lam_rm_b is not None:
            out.update(surf_a=surf_a, surf_b=surf_b, lam_rm_a=lam_rm_a, lam_rm_b=lam_rm_b)
        return out

    z_bands = [
        (0.09, 0.14), (0.14, 0.19), (0.19, 0.26), (0.26, 0.34),
        (0.34, 0.44), (0.44, 0.56), (0.56, 0.72), (0.72, 0.92),
    ]
    mcut_by_cls = des_y3_mstar_z(c_z) + 1.75
    r_max_by_cls = np.minimum(float(x_edges[-1]) * c_rlam_hiMpc, float(R_max_hiMpc))

    for zlo, zhi in z_bands:
        cm = np.where((c_z >= zlo) & (c_z < zhi))[0]
        if len(cm) == 0:
            continue
        theta_max = float(np.degrees(np.max(r_max_by_cls[cm]) / np.min(c_chi_hiMpc[cm]))) * 1.03
        ns = smatch_nside_for_radius(theta_max)
        mcut_band = float(des_y3_mstar_z(zhi) + 1.75)
        s_lo = float(np.min(c_s[cm])) - 5.85
        s_hi = float(np.max(c_s[cm])) + 5.85
        gm = np.where((g_mz <= mcut_band + 0.05) & (g_sg >= s_lo) & (g_sg <= s_hi))[0]
        if len(gm) == 0:
            continue

        pairs = smatch.match(
            c_ra_deg[cm], c_dec_deg[cm], theta_max, g_ra_deg[gm], g_dec_deg[gm], nside=ns, maxmatch=0
        )
        if len(pairs) == 0:
            continue

        ci = cm[pairs["i1"]]
        gi = gm[pairs["i2"]]
        ok_lum = g_mz[gi] <= mcut_by_cls[ci]
        if not np.any(ok_lum):
            continue
        ci = ci[ok_lum]
        gi = gi[ok_lum]
        r_pair = c_chi_hiMpc[ci] * np.arccos(np.clip(pairs["cosdist"][ok_lum], -1.0, 1.0))
        ok_r = r_pair <= r_max_by_cls[ci]
        if not np.any(ok_r):
            continue
        ci = ci[ok_r]
        gi = gi[ok_r]
        r_pair = r_pair[ok_r]
        ds = g_sg[gi] - c_s[ci]
        x_pair = r_pair / c_rlam_hiMpc[ci]
        sp = g_split[gi]

        in_ap = (x_pair <= 1.0) & (np.abs(ds) <= 3.5)
        if np.any(in_ap):
            ci_a = ci[in_ap]
            w_rad = _nfw_rad_weight(x_pair[in_ap])
            w_col = np.exp(-0.5 * (ds[in_ap] / 1.45) ** 2)
            s_val = np.maximum(c_lam[ci_a] / 20.0, 0.25) * w_rad * w_col
            w_rm = s_val / (s_val + 0.35)
            lam_rm += np.bincount(ci_a, weights=w_rm, minlength=n_cls)
            n_ap_unw += np.bincount(
                ci_a, weights=(np.abs(ds[in_ap]) <= 2.75).astype(np.float64), minlength=n_cls
            )
            if compute_ab and lam_rm_a is not None and lam_rm_b is not None:
                sp_a = sp[in_ap]
                ma = sp_a == 0
                mb = ~ma
                if np.any(ma):
                    lam_rm_a += np.bincount(ci_a[ma], weights=2.0 * w_rm[ma], minlength=n_cls)
                if np.any(mb):
                    lam_rm_b += np.bincount(ci_a[mb], weights=2.0 * w_rm[mb], minlength=n_cls)

        in_ring = r_pair > R_min_hiMpc
        if not np.any(in_ring):
            continue
        ci_r = ci[in_ring]
        x_r = x_pair[in_ring]
        ds_r = ds[in_ring]
        sp_r = sp[in_ring]

        xb = np.searchsorted(x_edges, x_r, side="right") - 1
        db = color_offset_to_band(ds_r)
        ok_cell = (xb >= 0) & (xb < n_rings) & (db >= 0)
        if not np.any(ok_cell):
            continue
        ci_c = ci_r[ok_cell]
        cell = xb[ok_cell] * n_dsb + db[ok_cell].astype(np.int64)
        idx = ci_c * n_cell + cell
        surf_tot += np.bincount(idx, minlength=n_cls * n_cell).reshape(n_cls, n_cell)
        if compute_ab and surf_a is not None and surf_b is not None:
            ma = sp_r[ok_cell] == 0
            mb = ~ma
            if np.any(ma):
                surf_a += np.bincount(
                    idx[ma], weights=np.full(int(ma.sum()), 2.0), minlength=n_cls * n_cell
                ).reshape(n_cls, n_cell)
            if np.any(mb):
                surf_b += np.bincount(
                    idx[mb], weights=np.full(int(mb.sum()), 2.0), minlength=n_cls * n_cell
                ).reshape(n_cls, n_cell)

    denom = (area_eff[:, :, None] * ds_widths[None, None, :]).reshape(n_cls, n_cell)
    ok_d = denom > 1e-12
    surf_tot = np.asarray(np.where(ok_d, surf_tot / np.where(ok_d, denom, 1.0), 0.0), dtype=np.float64)
    fg_ap = np.maximum(fg_cen, 0.05)
    lam_rm /= fg_ap
    n_ap_unw /= fg_ap
    out = {"surf_tot": surf_tot, "lam_rm": lam_rm, "n_ap_unw": n_ap_unw}
    if compute_ab and surf_a is not None and surf_b is not None and lam_rm_a is not None and lam_rm_b is not None:
        surf_a = np.asarray(np.where(ok_d, surf_a / np.where(ok_d, denom, 1.0), 0.0), dtype=np.float64)
        surf_b = np.asarray(np.where(ok_d, surf_b / np.where(ok_d, denom, 1.0), 0.0), dtype=np.float64)
        lam_rm_a /= fg_ap
        lam_rm_b /= fg_ap
        out.update(surf_a=surf_a, surf_b=surf_b, lam_rm_a=lam_rm_a, lam_rm_b=lam_rm_b)
    return out


def _update_chan_welford_batch(
    cnt_cur: int,
    mu_n_cur: FloatArray,
    m2_tot_cur: FloatArray,
    m2_ab_cur: FloatArray,
    mu_l_cur: float,
    m2_l_tot_cur: float,
    m2_l_ab_cur: float,
    m2_nl_tot_cur: FloatArray,
    m2_nl_ab_cur: FloatArray,
    st_b: FloatArray,
    sa_b: FloatArray,
    sb_b: FloatArray,
    l_b: FloatArray,
    la_b: FloatArray,
    lb_b: FloatArray,
) -> tuple[int, FloatArray, FloatArray, FloatArray, float, float, float, FloatArray, FloatArray]:
    """Numerically stable Chan/Welford batch update for full and half-split covariances."""
    nb = len(st_b)
    if nb == 0:
        return (
            cnt_cur, mu_n_cur, m2_tot_cur, m2_ab_cur,
            mu_l_cur, m2_l_tot_cur, m2_l_ab_cur, m2_nl_tot_cur, m2_nl_ab_cur,
        )

    mu_nb = st_b.mean(axis=0)
    mu_lb = float(l_b.mean())
    dn = st_b - mu_nb[None, :]
    dna = sa_b - mu_nb[None, :]
    dnb = sb_b - mu_nb[None, :]
    dl = l_b - mu_lb
    dla = la_b - mu_lb
    dlb = lb_b - mu_lb

    m2_tot_b = dn.T @ dn
    ab_b = dna.T @ dnb
    m2_ab_b = 0.5 * (ab_b + ab_b.T)
    m2_l_tot_b = float(np.dot(dl, dl))
    m2_l_ab_b = float(np.dot(dla, dlb))
    m2_nl_tot_b = dn.T @ dl
    m2_nl_ab_b = 0.5 * (dna.T @ dlb + dnb.T @ dla)

    if cnt_cur == 0:
        return (
            nb, mu_nb, m2_tot_b, m2_ab_b,
            mu_lb, m2_l_tot_b, m2_l_ab_b, m2_nl_tot_b, m2_nl_ab_b,
        )

    n_new = cnt_cur + nb
    delta_n = mu_nb - mu_n_cur
    delta_l = mu_lb - mu_l_cur
    fac = (cnt_cur * nb) / float(n_new)

    mu_n_new = mu_n_cur + delta_n * (nb / float(n_new))
    mu_l_new = mu_l_cur + delta_l * (nb / float(n_new))
    m2_tot_new = m2_tot_cur + m2_tot_b + fac * np.outer(delta_n, delta_n)
    m2_ab_new = m2_ab_cur + m2_ab_b + fac * np.outer(delta_n, delta_n)
    m2_l_tot_new = m2_l_tot_cur + m2_l_tot_b + fac * (delta_l * delta_l)
    m2_l_ab_new = m2_l_ab_cur + m2_l_ab_b + fac * (delta_l * delta_l)
    m2_nl_tot_new = m2_nl_tot_cur + m2_nl_tot_b + fac * (delta_n * delta_l)
    m2_nl_ab_new = m2_nl_ab_cur + m2_nl_ab_b + fac * (delta_n * delta_l)
    return (
        n_new, mu_n_new, m2_tot_new, m2_ab_new,
        mu_l_new, m2_l_tot_new, m2_l_ab_new, m2_nl_tot_new, m2_nl_ab_new,
    )


def _load_blind_clusters(
    cluster_catalog_path: Path,
    finder_variant: str,
) -> tuple[IntArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Load strictly blind observed cluster columns (id, ra, dec, z, lambda) from FITS or NPZ."""
    if cluster_catalog_path.suffix == ".npz":
        d = np.load(cluster_catalog_path)
        variant_map = {
            "optical_default": "R3_default",
            "true_centered": "R1_nomisc_perc",
            "deblended": "R2_deb_optcen",
        }
        mode_tag = variant_map.get(finder_variant, finder_variant)
        pfx = f"lgt5_vl50_{mode_tag}_"
        if (pfx + "ra") in d.files:
            ra = np.asarray(d[pfx + "ra"], dtype=np.float64)
            dec = np.asarray(d[pfx + "dec"], dtype=np.float64)
            z = np.asarray(d[pfx + "z"], dtype=np.float64)
            lam = np.asarray(d[pfx + "lambda"], dtype=np.float64)
            cid = np.arange(len(ra), dtype=np.int64)
            return cid, ra, dec, z, lam
        ra = np.asarray(d["ra"], dtype=np.float64)
        dec = np.asarray(d["dec"], dtype=np.float64)
        z = np.asarray(d["z"], dtype=np.float64)
        lam = np.asarray(d["lam_ob"] if "lam_ob" in d.files else d["lambda"], dtype=np.float64)
        cid_arr: IntArray = (
            np.asarray(d["cluster_id"], dtype=np.int64) if "cluster_id" in d.files else np.arange(len(ra), dtype=np.int64)
        )
        return cid_arr, ra, dec, z, lam

    cat = fitsio.read(str(cluster_catalog_path), ext=1)
    names = {c.lower(): c for c in cat.dtype.names}
    ra_col = names.get("ra", names.get("ra_deg", "RA"))
    dec_col = names.get("dec", names.get("dec_deg", "DEC"))
    z_col = names.get("z_lambda", names.get("z_lam", names.get("z", "Z_LAMBDA")))
    lam_col = names.get("lambda", names.get("lam_ob", names.get("lambda_chisq", "LAMBDA")))
    id_col = names.get("mem_match_id", names.get("cluster_id", names.get("id", "")))
    ra = np.asarray(cat[ra_col], dtype=np.float64)
    dec = np.asarray(cat[dec_col], dtype=np.float64)
    z = np.asarray(cat[z_col], dtype=np.float64)
    lam = np.asarray(cat[lam_col], dtype=np.float64)
    cid_fits: IntArray = np.asarray(cat[id_col], dtype=np.int64) if id_col else np.arange(len(ra), dtype=np.int64)
    return cid_fits, ra, dec, z, lam


@timed
def measure_sky_tile(
    cfg: AnalysisConfig,
    tile_idx: int,
    *,
    write_output: bool = True,
) -> tuple[SkyTileRichnessStack, Path | None]:
    """Measure blind 44-cell cluster & random richness profiles for one HEALPix nside=8 sky tile."""
    if cfg.run.profile_timings:
        reset_global_timings(enabled=True)

    grid = cfg.profile_grid
    x_edges = np.asarray(grid.R_over_Rlambda_edges, dtype=np.float64)
    ds_widths = np.array([b.width for b in grid.Delta_s_bands], dtype=np.float64)
    n_rings = grid.n_rings
    n_cell = grid.n_cells
    n_s = grid.n_color_slices
    z_cov_edges = np.asarray(cfg.binning.z_covariance_edges, dtype=np.float64)
    lam_cov_edges = np.asarray(cfg.binning.lambda_covariance_edges, dtype=np.float64)
    n_zc = len(z_cov_edges) - 1
    n_lc = len(lam_cov_edges) - 1

    manifest_path = Path(cfg.paths.sky_tile_manifest)
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    hp8 = int(manifest["supertiles"][tile_idx])

    prep_dir = Path(cfg.paths.prep_dir) if cfg.paths.prep_dir else manifest_path.parent
    zm_meta = json.loads((prep_dir / "zmask_meta.json").read_text(encoding="utf-8"))
    zm_hpix = np.load(prep_dir / "zmask_hpix_sorted.npy", mmap_mode="r")
    zm_fg = np.load(prep_dir / "zmask_fg_sorted.npy", mmap_mode="r")
    zm_zmax = np.load(prep_dir / "zmask_zmax_sorted.npy", mmap_mode="r")
    zm_nside = int(zm_meta["nside"])
    zm_nest = bool(zm_meta["nest"])

    s_grid_z, s_grid_s, s_edges, s_mid_list = load_color_coord_table(
        cfg.paths.color_coord_path,
        n_color_slices=n_s,
        z_min=float(z_cov_edges[0]),
        z_max=float(z_cov_edges[-1]),
    )
    cosmo_bundle = get_cosmology_bundle(cfg.cosmology)

    # Dynamic edge-buffer cap for R_max_hiMpc at the minimum science redshift
    chi_min = float(cosmo_bundle.chi_hiMpc(float(z_cov_edges[0])))
    r_buf_deg = math.degrees(grid.R_max_hiMpc / max(chi_min, 50.0)) + 0.5
    ra_c, dec_c = hpg.pixel_to_angle(8, hp8, nest=True)
    cap_deg = float(hpg.max_pixel_radius(8, degrees=True)) + max(r_buf_deg, 6.0)

    cp_ra_all = np.load(prep_dir / "cp1024_ra.npy", mmap_mode="r")
    cp_dec_all = np.load(prep_dir / "cp1024_dec.npy", mmap_mode="r")
    cp_fg_all = np.load(prep_dir / "cp1024_fg.npy", mmap_mode="r")
    m_cp = smatch.match(
        np.array([float(ra_c)]),
        np.array([float(dec_c)]),
        cap_deg,
        np.asarray(cp_ra_all),
        np.asarray(cp_dec_all),
        nside=64,
        maxmatch=0,
    )
    cp_idx = m_cp["i2"]
    cp_ra = np.asarray(cp_ra_all[cp_idx], dtype=np.float64)
    cp_dec = np.asarray(cp_dec_all[cp_idx], dtype=np.float64)
    cp_fg = np.asarray(cp_fg_all[cp_idx], dtype=np.float64)

    pix_dir = Path(cfg.paths.galaxy_catalog_dir)
    zred_dir = Path(cfg.paths.zred_catalog_dir)
    cand_tiles32 = hpg.query_circle(32, float(ra_c), float(dec_c), cap_deg, nest=False, inclusive=True)
    border_tiles32 = sorted(
        int(p32)
        for p32 in cand_tiles32
        if (pix_dir / f"bqe_{int(p32):07d}.fit").exists()
        and (zred_dir / f"bqe_zreds_{int(p32):07d}.fit").exists()
    )

    g_id_l, g_ra_l, g_dec_l, g_mz_l, g_zred_l = [], [], [], [], []
    for p32 in border_tiles32:
        bqe = fitsio.read(str(pix_dir / f"bqe_{p32:07d}.fit"), columns=["id", "ra", "dec", "refmag"], ext=1)
        zr = fitsio.read(str(zred_dir / f"bqe_zreds_{p32:07d}.fit"), columns=["ZRED", "CHISQ"], ext=1)
        ok_g = (zr["CHISQ"] >= 0.0) & (zr["CHISQ"] < 10.0) & (zr["ZRED"] >= 0.05)
        if np.any(ok_g):
            g_id_l.append(bqe["id"][ok_g].astype(np.int64))
            g_ra_l.append(bqe["ra"][ok_g].astype(np.float64))
            g_dec_l.append(bqe["dec"][ok_g].astype(np.float64))
            g_mz_l.append(bqe["refmag"][ok_g].astype(np.float64))
            g_zred_l.append(zr["ZRED"][ok_g].astype(np.float64))

    g_id = np.concatenate(g_id_l) if g_id_l else np.empty(0, dtype=np.int64)
    g_ra = np.concatenate(g_ra_l) if g_ra_l else np.empty(0, dtype=np.float64)
    g_dec = np.concatenate(g_dec_l) if g_dec_l else np.empty(0, dtype=np.float64)
    g_mz = np.concatenate(g_mz_l) if g_mz_l else np.empty(0, dtype=np.float64)
    g_sg = interp_color_coord(np.concatenate(g_zred_l), s_grid_z, s_grid_s) if g_zred_l else np.empty(0, dtype=np.float64)
    g_split = g_id & 1

    cid_all, ra_all, dec_all, z_all, lam_all = _load_blind_clusters(
        Path(cfg.paths.cluster_catalog), cfg.run.finder_variant
    )
    hp8_cls = hpg.angle_to_pixel(8, ra_all, dec_all, nest=True)
    in_fp_all = (z_all >= float(z_cov_edges[0])) & (z_all < float(z_cov_edges[-1])) & (lam_all >= float(lam_cov_edges[0]))
    fp_z = z_all[in_fp_all]
    fp_lam = lam_all[in_fp_all]
    c_idx = np.where((hp8_cls == hp8) & in_fp_all)[0]
    n_cls = len(c_idx)

    if n_cls > 0:
        c_id = cid_all[c_idx]
        c_ra = ra_all[c_idx]
        c_dec = dec_all[c_idx]
        c_z = z_all[c_idx]
        c_lam = lam_all[c_idx]
        c_chi = cosmo_bundle.chi_hiMpc(c_z)
        c_rlam = R_lambda_hiMpc(c_lam, c_z)
        c_s = interp_color_coord(c_z, s_grid_z, s_grid_s)
        c_sc = np.clip(np.searchsorted(s_edges, c_s, side="right") - 1, 0, n_s - 1).astype(np.int64)
        c_fg_cen, _ = lookup_zmask(c_ra, c_dec, zm_hpix, zm_fg, zm_zmax, zm_nside, zm_nest)
        c_area_eff, c_fg_ring = compute_annular_fracgood(
            c_ra, c_dec, c_chi, c_rlam, c_fg_cen, cp_ra, cp_dec, cp_fg,
            x_edges=x_edges, R_min_hiMpc=grid.R_min_hiMpc, R_max_hiMpc=grid.R_max_hiMpc,
            min_unmasked_pixels=grid.min_unmasked_pixels,
        )
        ext_c = measure_annular_field_cells(
            c_ra, c_dec, c_z, c_s, c_chi, c_rlam, c_lam, c_area_eff, c_fg_cen,
            g_ra, g_dec, g_mz, g_sg, g_split,
            x_edges=x_edges, ds_widths=ds_widths,
            R_min_hiMpc=grid.R_min_hiMpc, R_max_hiMpc=grid.R_max_hiMpc, compute_ab=False,
        )
        c_n_tot = ext_c["surf_tot"]
        c_lam_rm = ext_c["lam_rm"]
        c_n_ap = ext_c["n_ap_unw"]
        c_tile_id = np.full(n_cls, hp8, dtype=np.int64)
    else:
        c_id = np.empty(0, dtype=np.int64)
        c_ra = np.empty(0, dtype=np.float64)
        c_dec = np.empty(0, dtype=np.float64)
        c_z = np.empty(0, dtype=np.float64)
        c_lam = np.empty(0, dtype=np.float64)
        c_sc = np.empty(0, dtype=np.int64)
        c_rlam = np.empty(0, dtype=np.float64)
        c_fg_cen = np.empty(0, dtype=np.float64)
        c_fg_ring = np.empty((0, n_rings), dtype=np.float64)
        c_area_eff = np.empty((0, n_rings), dtype=np.float64)
        c_n_tot = np.empty((0, n_cell), dtype=np.float64)
        c_lam_rm = np.empty(0, dtype=np.float64)
        c_n_ap = np.empty(0, dtype=np.float64)
        c_tile_id = np.empty(0, dtype=np.int64)

    rng_rnd = np.random.default_rng(cfg.run.seed * 100_000 + tile_idx)
    n_rnd_t = int(round(grid.random_to_cluster_ratio * n_cls))

    rnd_cnt_s = np.zeros(n_s, dtype=np.int64)
    rnd_sum_s = np.zeros((n_s, n_cell), dtype=np.float64)
    rnd_cnt_zl = np.zeros((n_zc, n_lc), dtype=np.int64)
    rnd_mean_n_zl = np.zeros((n_zc, n_lc, n_cell), dtype=np.float64)
    rnd_m2_tot_zl = np.zeros((n_zc, n_lc, n_cell, n_cell), dtype=np.float64)
    rnd_m2_ab_zl = np.zeros((n_zc, n_lc, n_cell, n_cell), dtype=np.float64)
    rnd_mean_lrm_zl = np.zeros((n_zc, n_lc), dtype=np.float64)
    rnd_m2_lrm_tot_zl = np.zeros((n_zc, n_lc), dtype=np.float64)
    rnd_m2_lrm_ab_zl = np.zeros((n_zc, n_lc), dtype=np.float64)
    rnd_m2_nlrm_tot_zl = np.zeros((n_zc, n_lc, n_cell), dtype=np.float64)
    rnd_m2_nlrm_ab_zl = np.zeros((n_zc, n_lc, n_cell), dtype=np.float64)

    samp_n: FloatArray = np.empty((0, n_cell), dtype=np.float64)
    samp_lrm = np.empty(0, dtype=np.float64)
    samp_z = np.empty(0, dtype=np.float64)
    samp_lob = np.empty(0, dtype=np.float64)
    samp_sc = np.empty(0, dtype=np.int64)

    if n_rnd_t > 0:
        r_ra_all, r_dec_all, r_z_all, r_lam_all, r_fg_cen_all = sample_unit_sphere_randoms_tile(
            hp8, n_rnd_t, fp_z, fp_lam, zm_hpix, zm_fg, zm_zmax, zm_nside, zm_nest, rng_rnd,
            random_fracgood_min=grid.random_fracgood_min,
        )
        batch_size = 5000
        samp_l_n, samp_l_lrm, samp_l_z, samp_l_lob, samp_l_sc = [], [], [], [], []
        n_samp_rem = int(grid.n_random_sightlines_per_tile)

        for b0 in range(0, n_rnd_t, batch_size):
            b1 = min(b0 + batch_size, n_rnd_t)
            r_ra = r_ra_all[b0:b1]
            r_dec = r_dec_all[b0:b1]
            r_z = r_z_all[b0:b1]
            r_lam = r_lam_all[b0:b1]
            r_fg_cen = r_fg_cen_all[b0:b1]
            r_chi = cosmo_bundle.chi_hiMpc(r_z)
            r_rlam = R_lambda_hiMpc(r_lam, r_z)
            r_s = interp_color_coord(r_z, s_grid_z, s_grid_s)
            r_sc = np.clip(np.searchsorted(s_edges, r_s, side="right") - 1, 0, n_s - 1).astype(np.int64)
            r_area_eff, r_fg_ring = compute_annular_fracgood(
                r_ra, r_dec, r_chi, r_rlam, r_fg_cen, cp_ra, cp_dec, cp_fg,
                x_edges=x_edges, R_min_hiMpc=grid.R_min_hiMpc, R_max_hiMpc=grid.R_max_hiMpc,
                min_unmasked_pixels=grid.min_unmasked_pixels,
            )
            ok_r = np.all(r_fg_ring > grid.cluster_fracgood_min, axis=1) & np.all(r_area_eff > 1e-6, axis=1)
            if not np.any(ok_r):
                continue

            ext_r = measure_annular_field_cells(
                r_ra[ok_r], r_dec[ok_r], r_z[ok_r], r_s[ok_r], r_chi[ok_r], r_rlam[ok_r], r_lam[ok_r],
                r_area_eff[ok_r], r_fg_cen[ok_r], g_ra, g_dec, g_mz, g_sg, g_split,
                x_edges=x_edges, ds_widths=ds_widths,
                R_min_hiMpc=grid.R_min_hiMpc, R_max_hiMpc=grid.R_max_hiMpc, compute_ab=True,
            )
            st = ext_r["surf_tot"]
            sa = ext_r["surf_a"]
            sb = ext_r["surf_b"]
            lrm = ext_r["lam_rm"]
            lrma = ext_r["lam_rm_a"]
            lrmb = ext_r["lam_rm_b"]
            sc_o = r_sc[ok_r]
            z_o = r_z[ok_r]
            lam_o = r_lam[ok_r]

            rnd_cnt_s += np.bincount(sc_o, minlength=n_s)
            np.add.at(rnd_sum_s, sc_o, st)

            zb = np.searchsorted(z_cov_edges, z_o, side="right") - 1
            lb = np.searchsorted(lam_cov_edges, lam_o, side="right") - 1
            for zi in range(n_zc):
                mz = zb == zi
                if not np.any(mz):
                    continue
                for li in range(n_lc):
                    mzl = mz & (lb == li)
                    if not np.any(mzl):
                        continue
                    (
                        n_new, mu_n, m2_t, m2_a, mu_l, m2_lt, m2_la, m2_nlt, m2_nla
                    ) = _update_chan_welford_batch(
                        int(rnd_cnt_zl[zi, li]),
                        rnd_mean_n_zl[zi, li],
                        rnd_m2_tot_zl[zi, li],
                        rnd_m2_ab_zl[zi, li],
                        float(rnd_mean_lrm_zl[zi, li]),
                        float(rnd_m2_lrm_tot_zl[zi, li]),
                        float(rnd_m2_lrm_ab_zl[zi, li]),
                        rnd_m2_nlrm_tot_zl[zi, li],
                        rnd_m2_nlrm_ab_zl[zi, li],
                        st[mzl], sa[mzl], sb[mzl], lrm[mzl], lrma[mzl], lrmb[mzl],
                    )
                    rnd_cnt_zl[zi, li] = n_new
                    rnd_mean_n_zl[zi, li] = mu_n
                    rnd_m2_tot_zl[zi, li] = m2_t
                    rnd_m2_ab_zl[zi, li] = m2_a
                    rnd_mean_lrm_zl[zi, li] = mu_l
                    rnd_m2_lrm_tot_zl[zi, li] = m2_lt
                    rnd_m2_lrm_ab_zl[zi, li] = m2_la
                    rnd_m2_nlrm_tot_zl[zi, li] = m2_nlt
                    rnd_m2_nlrm_ab_zl[zi, li] = m2_nla

            if n_samp_rem > 0:
                take = min(n_samp_rem, len(st))
                samp_l_n.append(st[:take])
                samp_l_lrm.append(lrm[:take])
                samp_l_z.append(z_o[:take])
                samp_l_lob.append(lam_o[:take])
                samp_l_sc.append(sc_o[:take])
                n_samp_rem -= take

        if samp_l_n:
            samp_n = np.asarray(np.vstack(samp_l_n), dtype=np.float64)
            samp_lrm = np.concatenate(samp_l_lrm)
            samp_z = np.concatenate(samp_l_z)
            samp_lob = np.concatenate(samp_l_lob)
            samp_sc = np.concatenate(samp_l_sc)

    tile = SkyTileRichnessStack(
        tile_idx=int(tile_idx),
        hp8_pixel=hp8,
        cluster_id=c_id,
        ra_deg=c_ra,
        dec_deg=c_dec,
        z_lam=c_z,
        lam_ob=c_lam,
        sc_bin=c_sc,
        R_lam_hiMpc=c_rlam,
        fg_cen=c_fg_cen,
        fg_ring=c_fg_ring,
        area_ring_eff=c_area_eff,
        n_tot_cell=c_n_tot,
        lam_rm_op=c_lam_rm,
        n_ap_unw=c_n_ap,
        tile_id=c_tile_id,
        rnd_cnt_s=rnd_cnt_s,
        rnd_sum_s=rnd_sum_s,
        rnd_cnt_zl=rnd_cnt_zl,
        rnd_mean_n_zl=rnd_mean_n_zl,
        rnd_m2_tot_zl=rnd_m2_tot_zl,
        rnd_m2_ab_zl=rnd_m2_ab_zl,
        rnd_mean_lrm_zl=rnd_mean_lrm_zl,
        rnd_m2_lrm_tot_zl=rnd_m2_lrm_tot_zl,
        rnd_m2_lrm_ab_zl=rnd_m2_lrm_ab_zl,
        rnd_m2_nlrm_tot_zl=rnd_m2_nlrm_tot_zl,
        rnd_m2_nlrm_ab_zl=rnd_m2_nlrm_ab_zl,
        samp_n=samp_n,
        samp_lrm=samp_lrm,
        samp_z=samp_z,
        samp_lob=samp_lob,
        samp_sc=samp_sc,
        R_over_Rlambda_edges=x_edges,
        n_aperture_annuli=grid.n_aperture_annuli,
        Delta_s_widths=ds_widths,
        z_cov_edges=z_cov_edges,
        lam_cov_edges=lam_cov_edges,
        s_mid_list=s_mid_list,
        tile_timings=snapshot_global_timings(),
    )

    out_path: Path | None = None
    if write_output:
        out_dir = Path(cfg.paths.sky_tile_profiles_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = write_sky_tile_hdf5(out_dir / f"tile_{tile_idx:03d}_hp8_{hp8}.h5", tile)
    return tile, out_path
