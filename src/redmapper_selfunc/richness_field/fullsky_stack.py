"""Parallel Chan/Welford pooling of sky-tile HDF5 stacks into ``richness_field_stack.h5``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from redmapper_selfunc.utils.data_products import FullSkyRichnessStack, SkyTileRichnessStack
from redmapper_selfunc.utils.io import read_sky_tile_hdf5, write_fullsky_stack_hdf5
from redmapper_selfunc.utils.run_config import AnalysisConfig
from redmapper_selfunc.utils.timing import aggregate_tile_timings, timed

FloatArray = NDArray[np.float64]


def merge_chan_welford_stats(
    tiles: list[SkyTileRichnessStack],
) -> dict[str, Any]:
    """Pool per-tile Chan/Welford centered moments into exact full-sky means and covariances.

    Eliminates catastrophic cancellation of one-pass ``xxT - n * mu mu^T`` even at N >= 10^8.
    """
    if not tiles:
        raise ValueError("Cannot merge empty tile list")
    n_zc, n_lc, n_cell = tiles[0].rnd_mean_n_zl.shape

    cnt_zl = np.zeros((n_zc, n_lc), dtype=np.int64)
    mean_n = np.zeros((n_zc, n_lc, n_cell), dtype=np.float64)
    m2_tot = np.zeros((n_zc, n_lc, n_cell, n_cell), dtype=np.float64)
    m2_ab = np.zeros((n_zc, n_lc, n_cell, n_cell), dtype=np.float64)
    mean_l = np.zeros((n_zc, n_lc), dtype=np.float64)
    m2_l_tot = np.zeros((n_zc, n_lc), dtype=np.float64)
    m2_l_ab = np.zeros((n_zc, n_lc), dtype=np.float64)
    m2_nl_tot = np.zeros((n_zc, n_lc, n_cell), dtype=np.float64)
    m2_nl_ab = np.zeros((n_zc, n_lc, n_cell), dtype=np.float64)

    for tile in tiles:
        for zi in range(n_zc):
            for li in range(n_lc):
                nb = int(tile.rnd_cnt_zl[zi, li])
                if nb == 0:
                    continue
                na = int(cnt_zl[zi, li])
                if na == 0:
                    cnt_zl[zi, li] = nb
                    mean_n[zi, li] = tile.rnd_mean_n_zl[zi, li].copy()
                    m2_tot[zi, li] = tile.rnd_m2_tot_zl[zi, li].copy()
                    m2_ab[zi, li] = tile.rnd_m2_ab_zl[zi, li].copy()
                    mean_l[zi, li] = float(tile.rnd_mean_lrm_zl[zi, li])
                    m2_l_tot[zi, li] = float(tile.rnd_m2_lrm_tot_zl[zi, li])
                    m2_l_ab[zi, li] = float(tile.rnd_m2_lrm_ab_zl[zi, li])
                    m2_nl_tot[zi, li] = tile.rnd_m2_nlrm_tot_zl[zi, li].copy()
                    m2_nl_ab[zi, li] = tile.rnd_m2_nlrm_ab_zl[zi, li].copy()
                else:
                    n_new = na + nb
                    dn = tile.rnd_mean_n_zl[zi, li] - mean_n[zi, li]
                    dl = float(tile.rnd_mean_lrm_zl[zi, li]) - float(mean_l[zi, li])
                    fac = (na * nb) / float(n_new)
                    mean_n[zi, li] += dn * (nb / float(n_new))
                    mean_l[zi, li] += dl * (nb / float(n_new))
                    outer_dn = np.outer(dn, dn)
                    m2_tot[zi, li] += tile.rnd_m2_tot_zl[zi, li] + fac * outer_dn
                    m2_ab[zi, li] += tile.rnd_m2_ab_zl[zi, li] + fac * outer_dn
                    m2_l_tot[zi, li] += float(tile.rnd_m2_lrm_tot_zl[zi, li]) + fac * (dl * dl)
                    m2_l_ab[zi, li] += float(tile.rnd_m2_lrm_ab_zl[zi, li]) + fac * (dl * dl)
                    m2_nl_tot[zi, li] += tile.rnd_m2_nlrm_tot_zl[zi, li] + fac * (dn * dl)
                    m2_nl_ab[zi, li] += tile.rnd_m2_nlrm_ab_zl[zi, li] + fac * (dn * dl)
                    cnt_zl[zi, li] = n_new

    cov_tot = np.zeros_like(m2_tot)
    cov_ab = np.zeros_like(m2_ab)
    var_l_tot = np.zeros_like(m2_l_tot)
    var_l_ab = np.zeros_like(m2_l_ab)
    c0_tot = np.zeros_like(m2_nl_tot)
    c0_ab = np.zeros_like(m2_nl_ab)

    for zi in range(n_zc):
        for li in range(n_lc):
            n = int(cnt_zl[zi, li])
            if n < 2:
                continue
            denom = float(n - 1)
            ct = m2_tot[zi, li] / denom
            ca = m2_ab[zi, li] / denom
            cov_tot[zi, li] = 0.5 * (ct + ct.T)
            cov_ab[zi, li] = 0.5 * (ca + ca.T)
            var_l_tot[zi, li] = m2_l_tot[zi, li] / denom
            var_l_ab[zi, li] = m2_l_ab[zi, li] / denom
            c0_tot[zi, li] = m2_nl_tot[zi, li] / denom
            c0_ab[zi, li] = m2_nl_ab[zi, li] / denom

    return {
        "rnd_cnt_zl": cnt_zl,
        "rnd_mean_zl": mean_n,
        "rnd_cov_tot_zl": cov_tot,
        "rnd_cov_ab_zl": cov_ab,
        "rnd_lrm_mean_zl": mean_l,
        "rnd_lrm_var_zl": var_l_tot,
        "rnd_lrm_var_ab_zl": var_l_ab,
        "rnd_c0_tot_zl": c0_tot,
        "rnd_c0_ab_zl": c0_ab,
    }


@timed
def stack_fullsky(
    cfg: AnalysisConfig,
    *,
    tiles: list[SkyTileRichnessStack] | None = None,
    write_output: bool = True,
) -> tuple[FullSkyRichnessStack, Path | None]:
    """Pool sky-tile HDF5 files via parallel Chan/Welford into ``richness_field_stack.h5``."""
    if tiles is None:
        manifest_path = Path(cfg.paths.sky_tile_manifest)
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        in_dir = Path(cfg.paths.sky_tile_profiles_dir)
        loaded: list[SkyTileRichnessStack] = []
        for idx, hp8 in enumerate(manifest["supertiles"]):
            fp = in_dir / f"tile_{idx:03d}_hp8_{int(hp8)}.h5"
            if not fp.exists():
                raise FileNotFoundError(f"Missing sky-tile HDF5 file: {fp}")
            loaded.append(read_sky_tile_hdf5(fp))
        tiles = loaded

    merged = merge_chan_welford_stats(tiles)
    rnd_cnt_s = np.sum([t.rnd_cnt_s for t in tiles], axis=0)
    rnd_sum_s = np.sum([t.rnd_sum_s for t in tiles], axis=0)
    rnd_mean_s = rnd_sum_s / np.maximum(rnd_cnt_s, 1)[:, None]
    tile_timing_summary = aggregate_tile_timings([t.tile_timings for t in tiles if t.tile_timings])

    stack = FullSkyRichnessStack(
        cluster_id=np.concatenate([t.cluster_id for t in tiles]),
        ra_deg=np.concatenate([t.ra_deg for t in tiles]),
        dec_deg=np.concatenate([t.dec_deg for t in tiles]),
        z_lam=np.concatenate([t.z_lam for t in tiles]),
        lam_ob=np.concatenate([t.lam_ob for t in tiles]),
        sc_bin=np.concatenate([t.sc_bin for t in tiles]),
        R_lam_hiMpc=np.concatenate([t.R_lam_hiMpc for t in tiles]),
        fg_cen=np.concatenate([t.fg_cen for t in tiles]),
        fg_ring=np.concatenate([t.fg_ring for t in tiles], axis=0),
        area_ring_eff=np.concatenate([t.area_ring_eff for t in tiles], axis=0),
        n_tot_cell=np.concatenate([t.n_tot_cell for t in tiles], axis=0),
        lam_rm_op=np.concatenate([t.lam_rm_op for t in tiles]),
        n_ap_unw=np.concatenate([t.n_ap_unw for t in tiles]),
        tile_id=np.concatenate([t.tile_id for t in tiles]),
        rnd_cnt_s=rnd_cnt_s,
        rnd_mean_s=rnd_mean_s,
        rnd_cnt_zl=merged["rnd_cnt_zl"].astype(np.int64),
        rnd_mean_zl=merged["rnd_mean_zl"],
        rnd_cov_tot_zl=merged["rnd_cov_tot_zl"],
        rnd_cov_ab_zl=merged["rnd_cov_ab_zl"],
        rnd_lrm_mean_zl=merged["rnd_lrm_mean_zl"],
        rnd_lrm_var_zl=merged["rnd_lrm_var_zl"],
        rnd_lrm_var_ab_zl=merged["rnd_lrm_var_ab_zl"],
        rnd_c0_tot_zl=merged["rnd_c0_tot_zl"],
        rnd_c0_ab_zl=merged["rnd_c0_ab_zl"],
        samp_n=np.concatenate([t.samp_n for t in tiles], axis=0),
        samp_lrm=np.concatenate([t.samp_lrm for t in tiles]),
        samp_z=np.concatenate([t.samp_z for t in tiles]),
        samp_lob=np.concatenate([t.samp_lob for t in tiles]),
        samp_sc=np.concatenate([t.samp_sc for t in tiles]),
        R_over_Rlambda_edges=tiles[0].R_over_Rlambda_edges.copy(),
        n_aperture_annuli=tiles[0].n_aperture_annuli,
        Delta_s_widths=tiles[0].Delta_s_widths.copy(),
        z_cov_edges=tiles[0].z_cov_edges.copy(),
        lam_cov_edges=tiles[0].lam_cov_edges.copy(),
        s_mid_list=tiles[0].s_mid_list.copy(),
        tile_timing_summary=tile_timing_summary,
    )

    out_path: Path | None = None
    if write_output:
        out_path = write_fullsky_stack_hdf5(cfg.paths.fullsky_stack_path, stack)
    return stack, out_path
