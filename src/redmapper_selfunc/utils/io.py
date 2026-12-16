"""Atomic HDF5, FITS, and JSON I/O for the blind Estimator Output DataBlock.

Strictly blind: reads only optical observable columns from legacy NPZ stacks
and never writes simulation truth columns into the Estimator DataBlock.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fitsio
import h5py
import numpy as np

from redmapper_selfunc.utils.config_io import file_sha256, write_resolved_configs
from redmapper_selfunc.utils.data_products import (
    FullSkyRichnessStack,
    MemberRichnessInference,
    RichnessProfileCalibration,
    SkyTileRichnessStack,
)
from redmapper_selfunc.utils.model_parameters import SelectionModelParams
from redmapper_selfunc.utils.run_config import AnalysisConfig
from redmapper_selfunc.utils.timing import get_global_registry, timed


def _atomic_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    return Path(tmp_name)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _git_commit(repo_hint: Path | None = None) -> str:
    cwd = str(repo_hint) if repo_hint is not None else str(Path(__file__).resolve().parents[3])
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


@timed
def write_sky_tile_hdf5(path: str | Path, tile: SkyTileRichnessStack) -> Path:
    """Atomically write a ``SkyTileRichnessStack`` to HDF5."""
    target = Path(path)
    tmp = _atomic_path(target)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["tile_idx"] = int(tile.tile_idx)
            f.attrs["hp8_pixel"] = int(tile.hp8_pixel)
            f.attrs["n_aperture_annuli"] = int(tile.n_aperture_annuli)
            f.attrs["tile_timings_json"] = json.dumps(tile.tile_timings)

            g_cls = f.create_group("clusters")
            for k in (
                "cluster_id",
                "ra_deg",
                "dec_deg",
                "z_lam",
                "lam_ob",
                "sc_bin",
                "R_lam_hiMpc",
                "fg_cen",
                "fg_ring",
                "area_ring_eff",
                "n_tot_cell",
                "lam_rm_op",
                "n_ap_unw",
                "tile_id",
            ):
                g_cls.create_dataset(k, data=getattr(tile, k), compression="gzip", compression_opts=2)

            g_rnd = f.create_group("randoms")
            for k in (
                "rnd_cnt_s",
                "rnd_sum_s",
                "rnd_cnt_zl",
                "rnd_mean_n_zl",
                "rnd_m2_tot_zl",
                "rnd_m2_ab_zl",
                "rnd_mean_lrm_zl",
                "rnd_m2_lrm_tot_zl",
                "rnd_m2_lrm_ab_zl",
                "rnd_m2_nlrm_tot_zl",
                "rnd_m2_nlrm_ab_zl",
                "samp_n",
                "samp_lrm",
                "samp_z",
                "samp_lob",
                "samp_sc",
            ):
                g_rnd.create_dataset(k, data=getattr(tile, k), compression="gzip", compression_opts=2)

            g_grid = f.create_group("grid")
            g_grid.create_dataset("R_over_Rlambda_edges", data=tile.R_over_Rlambda_edges)
            g_grid.create_dataset("Delta_s_widths", data=tile.Delta_s_widths)
            g_grid.create_dataset("z_cov_edges", data=tile.z_cov_edges)
            g_grid.create_dataset("lam_cov_edges", data=tile.lam_cov_edges)
            g_grid.create_dataset("s_mid_list", data=tile.s_mid_list)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


@timed
def read_sky_tile_hdf5(path: str | Path) -> SkyTileRichnessStack:
    """Read a ``SkyTileRichnessStack`` from HDF5."""
    p = Path(path)
    with h5py.File(p, "r") as f:
        g_cls = f["clusters"]
        g_rnd = f["randoms"]
        g_grid = f["grid"]
        timings_raw = f.attrs.get("tile_timings_json", "{}")
        tile_timings = json.loads(str(timings_raw))
        return SkyTileRichnessStack(
            tile_idx=int(f.attrs["tile_idx"]),
            hp8_pixel=int(f.attrs["hp8_pixel"]),
            cluster_id=np.asarray(g_cls["cluster_id"], dtype=np.int64),
            ra_deg=np.asarray(g_cls["ra_deg"], dtype=np.float64),
            dec_deg=np.asarray(g_cls["dec_deg"], dtype=np.float64),
            z_lam=np.asarray(g_cls["z_lam"], dtype=np.float64),
            lam_ob=np.asarray(g_cls["lam_ob"], dtype=np.float64),
            sc_bin=np.asarray(g_cls["sc_bin"], dtype=np.int64),
            R_lam_hiMpc=np.asarray(g_cls["R_lam_hiMpc"], dtype=np.float64),
            fg_cen=np.asarray(g_cls["fg_cen"], dtype=np.float64),
            fg_ring=np.asarray(g_cls["fg_ring"], dtype=np.float64),
            area_ring_eff=np.asarray(g_cls["area_ring_eff"], dtype=np.float64),
            n_tot_cell=np.asarray(g_cls["n_tot_cell"], dtype=np.float64),
            lam_rm_op=np.asarray(g_cls["lam_rm_op"], dtype=np.float64),
            n_ap_unw=np.asarray(g_cls["n_ap_unw"], dtype=np.float64),
            tile_id=np.asarray(g_cls["tile_id"], dtype=np.int64),
            rnd_cnt_s=np.asarray(g_rnd["rnd_cnt_s"], dtype=np.int64),
            rnd_sum_s=np.asarray(g_rnd["rnd_sum_s"], dtype=np.float64),
            rnd_cnt_zl=np.asarray(g_rnd["rnd_cnt_zl"], dtype=np.int64),
            rnd_mean_n_zl=np.asarray(g_rnd["rnd_mean_n_zl"], dtype=np.float64),
            rnd_m2_tot_zl=np.asarray(g_rnd["rnd_m2_tot_zl"], dtype=np.float64),
            rnd_m2_ab_zl=np.asarray(g_rnd["rnd_m2_ab_zl"], dtype=np.float64),
            rnd_mean_lrm_zl=np.asarray(g_rnd["rnd_mean_lrm_zl"], dtype=np.float64),
            rnd_m2_lrm_tot_zl=np.asarray(g_rnd["rnd_m2_lrm_tot_zl"], dtype=np.float64),
            rnd_m2_lrm_ab_zl=np.asarray(g_rnd["rnd_m2_lrm_ab_zl"], dtype=np.float64),
            rnd_m2_nlrm_tot_zl=np.asarray(g_rnd["rnd_m2_nlrm_tot_zl"], dtype=np.float64),
            rnd_m2_nlrm_ab_zl=np.asarray(g_rnd["rnd_m2_nlrm_ab_zl"], dtype=np.float64),
            samp_n=np.asarray(g_rnd["samp_n"], dtype=np.float64),
            samp_lrm=np.asarray(g_rnd["samp_lrm"], dtype=np.float64),
            samp_z=np.asarray(g_rnd["samp_z"], dtype=np.float64),
            samp_lob=np.asarray(g_rnd["samp_lob"], dtype=np.float64),
            samp_sc=np.asarray(g_rnd["samp_sc"], dtype=np.int64),
            R_over_Rlambda_edges=np.asarray(g_grid["R_over_Rlambda_edges"], dtype=np.float64),
            n_aperture_annuli=int(f.attrs["n_aperture_annuli"]),
            Delta_s_widths=np.asarray(g_grid["Delta_s_widths"], dtype=np.float64),
            z_cov_edges=np.asarray(g_grid["z_cov_edges"], dtype=np.float64),
            lam_cov_edges=np.asarray(g_grid["lam_cov_edges"], dtype=np.float64),
            s_mid_list=np.asarray(g_grid["s_mid_list"], dtype=np.float64),
            tile_timings=tile_timings,
        )


@timed
def write_fullsky_stack_hdf5(path: str | Path, stack: FullSkyRichnessStack) -> Path:
    """Atomically write ``richness_field_stack.h5`` following the Output DataBlock contract."""
    target = Path(path)
    tmp = _atomic_path(target)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["n_aperture_annuli"] = int(stack.n_aperture_annuli)
            f.attrs["tile_timing_summary_json"] = json.dumps(stack.tile_timing_summary)

            g_prof = f.create_group("profiles")
            g_prof.create_dataset("cluster_id", data=stack.cluster_id, compression="gzip", compression_opts=2)
            g_prof.create_dataset("ra_deg", data=stack.ra_deg, compression="gzip", compression_opts=2)
            g_prof.create_dataset("dec_deg", data=stack.dec_deg, compression="gzip", compression_opts=2)
            g_prof.create_dataset("z_lam", data=stack.z_lam, compression="gzip", compression_opts=2)
            g_prof.create_dataset("lam_ob", data=stack.lam_ob, compression="gzip", compression_opts=2)
            g_prof.create_dataset("sc_bin", data=stack.sc_bin, compression="gzip", compression_opts=2)
            g_prof.create_dataset("R_lam_hiMpc", data=stack.R_lam_hiMpc, compression="gzip", compression_opts=2)
            g_prof.create_dataset("fg_cen", data=stack.fg_cen, compression="gzip", compression_opts=2)
            g_prof.create_dataset("fracgood_ring", data=stack.fg_ring, compression="gzip", compression_opts=2)
            g_prof.create_dataset("area_ring_eff", data=stack.area_ring_eff, compression="gzip", compression_opts=2)
            g_prof.create_dataset("n_lam_tot", data=stack.n_tot_cell, compression="gzip", compression_opts=2)
            g_prof.create_dataset("lam_rm_op", data=stack.lam_rm_op, compression="gzip", compression_opts=2)
            g_prof.create_dataset("n_ap_unw", data=stack.n_ap_unw, compression="gzip", compression_opts=2)
            g_prof.create_dataset("tile_id", data=stack.tile_id, compression="gzip", compression_opts=2)
            g_prof.create_dataset("n_lam_rnd", data=stack.rnd_mean_s, compression="gzip", compression_opts=2)
            g_prof.create_dataset("rnd_cnt_s", data=stack.rnd_cnt_s)
            g_prof.create_dataset("s_mid_list", data=stack.s_mid_list)

            g_cov = f.create_group("covariance")
            g_cov.create_dataset("rnd_cnt_zl", data=stack.rnd_cnt_zl)
            g_cov.create_dataset("rnd_mean_zl", data=stack.rnd_mean_zl)
            g_cov.create_dataset("cov_rnd_tot", data=stack.rnd_cov_tot_zl)
            g_cov.create_dataset("cov_rnd_clust", data=stack.rnd_cov_ab_zl)
            g_cov.create_dataset("c0_rnd_tot", data=stack.rnd_c0_tot_zl)
            g_cov.create_dataset("c0_rnd_clust", data=stack.rnd_c0_ab_zl)
            g_cov.create_dataset("c0_rnd_shot", data=stack.rnd_c0_tot_zl - stack.rnd_c0_ab_zl)
            lam_safe = np.maximum(stack.rnd_lrm_mean_zl, 1e-6)
            g_cov.create_dataset(
                "D_shot", data=(stack.rnd_lrm_var_zl - stack.rnd_lrm_var_ab_zl) / lam_safe
            )
            g_cov.create_dataset("xi_ll_rnd", data=stack.rnd_lrm_var_ab_zl / (lam_safe ** 2))

            g_rnd = f.create_group("randoms")
            g_rnd.create_dataset("lam_rnd", data=stack.rnd_lrm_mean_zl)
            g_rnd.create_dataset("var_rnd_tot", data=stack.rnd_lrm_var_zl)
            g_rnd.create_dataset("var_rnd_clust", data=stack.rnd_lrm_var_ab_zl)
            g_rnd.create_dataset("samp_n", data=stack.samp_n, compression="gzip", compression_opts=2)
            g_rnd.create_dataset("samp_lrm", data=stack.samp_lrm, compression="gzip", compression_opts=2)
            g_rnd.create_dataset("samp_z", data=stack.samp_z, compression="gzip", compression_opts=2)
            g_rnd.create_dataset("samp_lob", data=stack.samp_lob, compression="gzip", compression_opts=2)
            g_rnd.create_dataset("samp_sc", data=stack.samp_sc, compression="gzip", compression_opts=2)

            g_grid = f.create_group("grid")
            g_grid.create_dataset("R_over_Rlambda_edges", data=stack.R_over_Rlambda_edges)
            g_grid.create_dataset("Delta_s_bands", data=stack.Delta_s_widths)
            g_grid.create_dataset("z_cov_edges", data=stack.z_cov_edges)
            g_grid.create_dataset("lam_cov_edges", data=stack.lam_cov_edges)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def _load_s_mid_fallback(
    n_color_slices: int,
    color_coord_path: str | Path | None = None,
    color_midpoints_path: str | Path | None = None,
) -> np.ndarray:
    """Recover s_mid_list from color_coord file, midpoints file, or uniform [0, 26.4] fallback."""
    if color_midpoints_path is not None and Path(color_midpoints_path).exists():
        cp = Path(color_midpoints_path)
        if cp.suffix == ".npz":
            d = np.load(cp)
            for k in ("s_mid_list", "s96_mid"):
                if k in d.files:
                    return np.asarray(d[k], dtype=np.float64)
        elif cp.suffix in (".h5", ".hdf5"):
            with h5py.File(cp, "r") as f:
                if "s_mid_list" in f:
                    return np.asarray(f["s_mid_list"], dtype=np.float64)

    if color_coord_path is not None and Path(color_coord_path).exists():
        cc_path = Path(color_coord_path)
        if cc_path.suffix == ".npz":
            cc = np.load(cc_path)
            z_g = np.asarray(cc["z"], dtype=np.float64)
            s_g = np.asarray(cc["s"], dtype=np.float64)
        else:
            with h5py.File(cc_path, "r") as f:
                z_g = np.asarray(f["z"], dtype=np.float64)
                s_g = np.asarray(f["s"], dtype=np.float64)
        s_min = float(np.interp(0.10, z_g, s_g))
        s_max = float(np.interp(0.90, z_g, s_g))
        edges = np.linspace(s_min, s_max, n_color_slices + 1)
        return 0.5 * (edges[:-1] + edges[1:])

    edges = np.linspace(0.0, 26.4, n_color_slices + 1)
    return 0.5 * (edges[:-1] + edges[1:])


@timed
def read_fullsky_stack(
    path: str | Path,
    *,
    color_coord_path: str | Path | None = None,
    color_midpoints_path: str | Path | None = None,
) -> FullSkyRichnessStack:
    """Read ``FullSkyRichnessStack`` from HDF5 or a legacy Cannon full-sky NPZ file.

    Strictly blind: ignores any simulation truth columns present in legacy NPZ files.
    """
    p = Path(path)
    if p.suffix in (".h5", ".hdf5"):
        with h5py.File(p, "r") as f:
            gp = f["profiles"]
            gc = f["covariance"]
            gr = f["randoms"]
            gg = f["grid"]
            tile_timings = json.loads(str(f.attrs.get("tile_timing_summary_json", "{}")))
            return FullSkyRichnessStack(
                cluster_id=np.asarray(gp["cluster_id"], dtype=np.int64),
                ra_deg=np.asarray(gp["ra_deg"], dtype=np.float64),
                dec_deg=np.asarray(gp["dec_deg"], dtype=np.float64),
                z_lam=np.asarray(gp["z_lam"], dtype=np.float64),
                lam_ob=np.asarray(gp["lam_ob"], dtype=np.float64),
                sc_bin=np.asarray(gp["sc_bin"], dtype=np.int64),
                R_lam_hiMpc=np.asarray(gp["R_lam_hiMpc"], dtype=np.float64),
                fg_cen=np.asarray(gp["fg_cen"], dtype=np.float64),
                fg_ring=np.asarray(gp["fracgood_ring"], dtype=np.float64),
                area_ring_eff=np.asarray(gp["area_ring_eff"], dtype=np.float64),
                n_tot_cell=np.asarray(gp["n_lam_tot"], dtype=np.float64),
                lam_rm_op=np.asarray(gp["lam_rm_op"], dtype=np.float64),
                n_ap_unw=np.asarray(gp["n_ap_unw"], dtype=np.float64),
                tile_id=np.asarray(gp["tile_id"], dtype=np.int64),
                rnd_cnt_s=np.asarray(gp["rnd_cnt_s"], dtype=np.int64),
                rnd_mean_s=np.asarray(gp["n_lam_rnd"], dtype=np.float64),
                rnd_cnt_zl=np.asarray(gc["rnd_cnt_zl"], dtype=np.int64),
                rnd_mean_zl=np.asarray(gc["rnd_mean_zl"], dtype=np.float64),
                rnd_cov_tot_zl=np.asarray(gc["cov_rnd_tot"], dtype=np.float64),
                rnd_cov_ab_zl=np.asarray(gc["cov_rnd_clust"], dtype=np.float64),
                rnd_lrm_mean_zl=np.asarray(gr["lam_rnd"], dtype=np.float64),
                rnd_lrm_var_zl=np.asarray(gr["var_rnd_tot"], dtype=np.float64),
                rnd_lrm_var_ab_zl=np.asarray(gr["var_rnd_clust"], dtype=np.float64),
                rnd_c0_tot_zl=np.asarray(gc["c0_rnd_tot"], dtype=np.float64),
                rnd_c0_ab_zl=np.asarray(gc["c0_rnd_clust"], dtype=np.float64),
                samp_n=np.asarray(gr["samp_n"], dtype=np.float64),
                samp_lrm=np.asarray(gr["samp_lrm"], dtype=np.float64),
                samp_z=np.asarray(gr["samp_z"], dtype=np.float64),
                samp_lob=np.asarray(gr["samp_lob"], dtype=np.float64),
                samp_sc=np.asarray(gr["samp_sc"], dtype=np.int64),
                R_over_Rlambda_edges=np.asarray(gg["R_over_Rlambda_edges"], dtype=np.float64),
                n_aperture_annuli=int(f.attrs["n_aperture_annuli"]),
                Delta_s_widths=np.asarray(gg["Delta_s_bands"], dtype=np.float64),
                z_cov_edges=np.asarray(gg["z_cov_edges"], dtype=np.float64),
                lam_cov_edges=np.asarray(gg["lam_cov_edges"], dtype=np.float64),
                s_mid_list=np.asarray(gp["s_mid_list"], dtype=np.float64),
                tile_timing_summary=tile_timings,
            )

    # Legacy Cannon NPZ reader (strictly blind: never loads lam_1h/host_uid/r_off_mpc/h_m200m)
    d = np.load(p, allow_pickle=False)
    n_cls = len(d["z"])
    rnd_mean_s = np.asarray(d["rnd_mean_s96"], dtype=np.float64)
    n_s = int(rnd_mean_s.shape[0])
    if "s_mid_list" in d.files:
        s_mid = np.asarray(d["s_mid_list"], dtype=np.float64)
    elif "s96_mid" in d.files:
        s_mid = np.asarray(d["s96_mid"], dtype=np.float64)
    else:
        s_mid = _load_s_mid_fallback(
            n_s,
            color_coord_path=color_coord_path,
            color_midpoints_path=color_midpoints_path,
        )

    return FullSkyRichnessStack(
        cluster_id=np.arange(n_cls, dtype=np.int64),
        ra_deg=np.asarray(d["ra"], dtype=np.float64),
        dec_deg=np.asarray(d["dec"], dtype=np.float64),
        z_lam=np.asarray(d["z"], dtype=np.float64),
        lam_ob=np.asarray(d["lam_ob"], dtype=np.float64),
        sc_bin=np.asarray(d["sc_bin"], dtype=np.int64),
        R_lam_hiMpc=np.asarray(d["rlam_com"], dtype=np.float64),
        fg_cen=np.asarray(d["fg_cen"], dtype=np.float64),
        fg_ring=np.asarray(d["fg_x11"], dtype=np.float64),
        area_ring_eff=np.asarray(d["area_x11_eff"], dtype=np.float64),
        n_tot_cell=np.asarray(d["n_tot_44"], dtype=np.float64),
        lam_rm_op=np.asarray(d["lam_rm_op"], dtype=np.float64),
        n_ap_unw=np.asarray(d["n_ap_unw"], dtype=np.float64),
        tile_id=np.asarray(d["tile_id"], dtype=np.int64),
        rnd_cnt_s=np.asarray(d["rnd_cnt_s96"], dtype=np.int64),
        rnd_mean_s=rnd_mean_s,
        rnd_cnt_zl=np.asarray(d["rnd_cnt_zl"], dtype=np.int64),
        rnd_mean_zl=np.asarray(d["rnd_mean_zl"], dtype=np.float64),
        rnd_cov_tot_zl=np.asarray(d["rnd_cov_tot_zl"], dtype=np.float64),
        rnd_cov_ab_zl=np.asarray(d["rnd_cov_ab_zl"], dtype=np.float64),
        rnd_lrm_mean_zl=np.asarray(d["rnd_lrm_mean_zl"], dtype=np.float64),
        rnd_lrm_var_zl=np.asarray(d["rnd_lrm_var_zl"], dtype=np.float64),
        rnd_lrm_var_ab_zl=np.asarray(d["rnd_lrm_var_ab_zl"], dtype=np.float64),
        rnd_c0_tot_zl=np.asarray(d["rnd_c0_tot_zl"], dtype=np.float64),
        rnd_c0_ab_zl=np.asarray(d["rnd_c0_ab_zl"], dtype=np.float64),
        samp_n=np.asarray(d["samp_n"], dtype=np.float64),
        samp_lrm=np.asarray(d["samp_lrm"], dtype=np.float64),
        samp_z=np.asarray(d["samp_z"], dtype=np.float64),
        samp_lob=np.asarray(d["samp_lob"], dtype=np.float64),
        samp_sc=np.asarray(d["samp_sc"], dtype=np.int64),
        R_over_Rlambda_edges=np.asarray(d["X11_edges"], dtype=np.float64),
        n_aperture_annuli=int(d["n_in_x"]),
        Delta_s_widths=np.asarray(d["ds_band_widths"], dtype=np.float64),
        z_cov_edges=np.asarray(d["z_cov_edges"], dtype=np.float64),
        lam_cov_edges=np.asarray(d["l_cov_edges"], dtype=np.float64),
        s_mid_list=s_mid,
        tile_timing_summary={},
    )


@timed
def write_selection_model_hdf5(
    path: str | Path,
    calibrations: list[RichnessProfileCalibration],
    inferences: list[MemberRichnessInference] | None = None,
) -> Path:
    """Atomically write ``selection_model.h5`` with compact power-law & Schechter parameters."""
    target = Path(path)
    tmp = _atomic_path(target)
    inf_by_z = {inf.z_label: inf for inf in (inferences or [])}
    try:
        with h5py.File(tmp, "w") as f:
            g_cal = f.create_group("calibration_params")
            g_br = f.create_group("bridge_params")
            g_dec = f.create_group("deconvolution_bins")
            g_der = f.create_group("derived_profiles")

            for cal in calibrations:
                zc = g_cal.create_group(cal.z_label)
                zc.attrs["z_min"] = float(cal.z_min)
                zc.attrs["z_max"] = float(cal.z_max)
                zc.attrs["z_eff"] = float(cal.z_eff)
                zc.attrs["dz_ds"] = float(cal.dz_ds)
                zc.attrs["A2h_kk_20"] = float(cal.A2h_kk_20)
                zc.attrs["beta_bh"] = float(cal.beta_bh)
                zc.attrs["logL_counts"] = float(cal.logL_counts)
                zc.attrs["chi2_perp"] = float(cal.chi2_perp)
                zc.attrs["chi2_red_stack"] = float(cal.chi2_red_stack)
                zc.attrs["opt_success"] = bool(cal.opt_success)
                zc.attrs["opt_nit"] = int(cal.opt_nit)
                zc.attrs["profile_params_json"] = json.dumps(cal.profile_params)
                zc.attrs["schechter_params_json"] = json.dumps(cal.schechter_params)
                zc.attrs["sightline_params_json"] = json.dumps(cal.sightline_params)
                zc.attrs["xi_summary_json"] = json.dumps(cal.xi_summary)
                zc.attrs["eta_R_bins_json"] = json.dumps(cal.eta_R_bins)
                zc.attrs["b_bg_stack_json"] = json.dumps(cal.b_bg_stack)
                zc.attrs["blind_prior_obs_json"] = json.dumps(cal.blind_prior_obs)

                zd = g_der.create_group(cal.z_label)
                zd.attrs["stack_profiles_json"] = json.dumps(cal.stack_profiles)

                inf = inf_by_z.get(cal.z_label)
                if inf is not None:
                    zb = g_br.create_group(cal.z_label)
                    zb.attrs["alpha_poor"] = float(inf.alpha_poor)
                    zb.attrs["alpha_rich"] = float(inf.alpha_rich)
                    zb.attrs["alpha_perc"] = float(inf.alpha_perc)
                    for k, v in inf.bridge_params.items():
                        zb.attrs[k] = float(v)
                    if inf.lagrange_diag is not None:
                        zb.attrs["lagrange_diag_json"] = json.dumps(inf.lagrange_diag)

                    zdec = g_dec.create_group(cal.z_label)
                    zdec.attrs["bins_json"] = json.dumps(inf.deconvolution_bins)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


@timed
def write_cluster_catalog_fits(
    path: str | Path,
    inferences: list[MemberRichnessInference],
) -> Path:
    """Atomically write the blind per-cluster ``cluster_catalog.fits`` table."""
    target = Path(path)
    tmp = _atomic_path(target)
    try:
        if not inferences:
            raise ValueError("Cannot write cluster_catalog.fits with zero redshift slices")
        dtype = [
            ("cluster_idx", "i8"),
            ("cluster_id", "i8"),
            ("ra_deg", "f8"),
            ("dec_deg", "f8"),
            ("z_lam", "f8"),
            ("lam_ob", "f8"),
            ("R_lam_hiMpc", "f8"),
            ("lam_1h_mean", "f8"),
            ("lam_1h_median", "f8"),
            ("lam_1h_mode", "f8"),
            ("lam_1h_std", "f8"),
            ("lam_1h_q16", "f8"),
            ("lam_1h_q84", "f8"),
            ("lam_1h_draw", "f8"),
            ("lam_1h_hyb_mean", "f8"),
            ("lam_1h_hyb_draw", "f8"),
            ("lam_1h_freq", "f8"),
            ("lam_2h_mean", "f8"),
            ("lam_2h_draw", "f8"),
            ("f_1h_mean", "f8"),
            ("chi2_profile", "f8"),
            ("n_valid_rings", "i4"),
            ("b_bg_local", "f8"),
            ("n_neighbors", "i4"),
            ("bin_idx", "i4"),
            ("quality_flag", "i4"),
            ("z_label", "U16"),
        ]
        n_tot = sum(len(inf.cluster_id) for inf in inferences)
        arr = np.empty(n_tot, dtype=dtype)
        pos = 0
        for inf in inferences:
            m = len(inf.cluster_id)
            sl = slice(pos, pos + m)
            arr["cluster_idx"][sl] = inf.cluster_idx
            arr["cluster_id"][sl] = inf.cluster_id
            arr["ra_deg"][sl] = inf.ra_deg
            arr["dec_deg"][sl] = inf.dec_deg
            arr["z_lam"][sl] = inf.z_lam
            arr["lam_ob"][sl] = inf.lam_ob
            arr["R_lam_hiMpc"][sl] = inf.R_lam_hiMpc
            arr["lam_1h_mean"][sl] = inf.lam_1h_mean
            arr["lam_1h_median"][sl] = inf.lam_1h_median
            arr["lam_1h_mode"][sl] = inf.lam_1h_mode
            arr["lam_1h_std"][sl] = inf.lam_1h_std
            arr["lam_1h_q16"][sl] = inf.lam_1h_q16
            arr["lam_1h_q84"][sl] = inf.lam_1h_q84
            arr["lam_1h_draw"][sl] = inf.lam_1h_draw
            arr["lam_1h_hyb_mean"][sl] = inf.lam_1h_hyb_mean
            arr["lam_1h_hyb_draw"][sl] = inf.lam_1h_hyb_draw
            arr["lam_1h_freq"][sl] = inf.lam_1h_freq
            arr["lam_2h_mean"][sl] = inf.lam_2h_mean
            arr["lam_2h_draw"][sl] = inf.lam_2h_draw
            arr["f_1h_mean"][sl] = inf.f_1h_mean
            arr["chi2_profile"][sl] = inf.chi2_profile
            arr["n_valid_rings"][sl] = inf.n_valid_rings
            arr["b_bg_local"][sl] = inf.b_bg_local
            arr["n_neighbors"][sl] = inf.n_neighbors
            arr["bin_idx"][sl] = inf.bin_idx
            arr["quality_flag"][sl] = inf.quality_flag
            arr["z_label"][sl] = inf.z_label
            pos += m

        fitsio.write(str(tmp), arr, extname="CLUSTERS", clobber=True)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


@timed
def write_datablock_manifest(
    out_dir: str | Path,
    cfg: AnalysisConfig,
    params: SelectionModelParams,
    *,
    yaml_path: str | Path | None = None,
    ini_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``run_manifest.json``, ``timing_profile.json``, and resolved YAML/INI."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    resolved_yaml, resolved_ini = write_resolved_configs(out, cfg, params)

    reg = get_global_registry()
    wall_s = reg.wall_elapsed_s
    timing_rows = reg.summary_rows(wall_s=wall_s)

    timing_payload = {
        "wall_elapsed_s": float(wall_s),
        "functions": timing_rows,
    }
    timing_path = out / "timing_profile.json"
    timing_path.write_text(json.dumps(timing_payload, indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "run_name": cfg.run.name,
        "run_tag": cfg.run.tag,
        "finder_variant": cfg.run.finder_variant,
        "git_commit": _git_commit(),
        "packages": {
            "redmapper_selfunc": _pkg_version("redmapper-selfunc"),
            "clenspy": _pkg_version("clenspy"),
            "redmapper": _pkg_version("redmapper"),
            "smatch": _pkg_version("smatch"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
        },
        "config_sha256": file_sha256(yaml_path) if yaml_path else file_sha256(resolved_yaml),
        "params_ini_sha256": file_sha256(ini_path) if ini_path else file_sha256(resolved_ini),
        "resolved_config": resolved_yaml.name,
        "resolved_params_ini": resolved_ini.name,
        "timing_profile": timing_path.name,
        "wall_elapsed_s": float(wall_s),
        "timings": timing_rows,
    }
    if extra:
        manifest.update(extra)

    manifest_path = out / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path, timing_path
