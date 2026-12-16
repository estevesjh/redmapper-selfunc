"""Tests for parallel Chan/Welford full-sky stacking and atomic HDF5 round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from redmapper_selfunc.richness_field.annular_density import _update_chan_welford_batch
from redmapper_selfunc.richness_field.fullsky_stack import merge_chan_welford_stats
from redmapper_selfunc.utils.data_products import SkyTileRichnessStack
from redmapper_selfunc.utils.io import read_sky_tile_hdf5, write_sky_tile_hdf5


def _make_synthetic_tile(tile_idx: int, rng: np.random.Generator, n_rnd: int = 80) -> tuple[SkyTileRichnessStack, np.ndarray, np.ndarray]:
    n_cell = 8
    n_rings = 2
    st = rng.normal(loc=5.0, scale=1.2, size=(n_rnd, n_cell))
    sa = st + rng.normal(scale=0.3, size=(n_rnd, n_cell))
    sb = st + rng.normal(scale=0.3, size=(n_rnd, n_cell))
    lrm = rng.normal(loc=10.0, scale=2.0, size=n_rnd)
    la = lrm + rng.normal(scale=0.4, size=n_rnd)
    lb = lrm + rng.normal(scale=0.4, size=n_rnd)

    n_new, mu_n, m2_t, m2_a, mu_l, m2_lt, m2_la, m2_nlt, m2_nla = _update_chan_welford_batch(
        0,
        np.zeros(n_cell),
        np.zeros((n_cell, n_cell)),
        np.zeros((n_cell, n_cell)),
        0.0,
        0.0,
        0.0,
        np.zeros(n_cell),
        np.zeros(n_cell),
        st, sa, sb, lrm, la, lb,
    )

    tile = SkyTileRichnessStack(
        tile_idx=tile_idx,
        hp8_pixel=tile_idx,
        cluster_id=np.array([tile_idx], dtype=np.int64),
        ra_deg=np.array([10.0], dtype=np.float64),
        dec_deg=np.array([0.0], dtype=np.float64),
        z_lam=np.array([0.3], dtype=np.float64),
        lam_ob=np.array([25.0], dtype=np.float64),
        sc_bin=np.array([0], dtype=np.int64),
        R_lam_hiMpc=np.array([1.0], dtype=np.float64),
        fg_cen=np.array([0.95], dtype=np.float64),
        fg_ring=np.ones((1, n_rings), dtype=np.float64),
        area_ring_eff=np.ones((1, n_rings), dtype=np.float64),
        n_tot_cell=np.ones((1, n_cell), dtype=np.float64),
        lam_rm_op=np.array([20.0], dtype=np.float64),
        n_ap_unw=np.array([22.0], dtype=np.float64),
        tile_id=np.array([tile_idx], dtype=np.int64),
        rnd_cnt_s=np.array([n_rnd], dtype=np.int64),
        rnd_sum_s=st.sum(axis=0, keepdims=True),
        rnd_cnt_zl=np.array([[n_new]], dtype=np.int64),
        rnd_mean_n_zl=mu_n[None, None, :],
        rnd_m2_tot_zl=m2_t[None, None, :, :],
        rnd_m2_ab_zl=m2_a[None, None, :, :],
        rnd_mean_lrm_zl=np.array([[mu_l]], dtype=np.float64),
        rnd_m2_lrm_tot_zl=np.array([[m2_lt]], dtype=np.float64),
        rnd_m2_lrm_ab_zl=np.array([[m2_la]], dtype=np.float64),
        rnd_m2_nlrm_tot_zl=m2_nlt[None, None, :],
        rnd_m2_nlrm_ab_zl=m2_nla[None, None, :],
        samp_n=st[:5],
        samp_lrm=lrm[:5],
        samp_z=np.full(5, 0.3),
        samp_lob=np.full(5, 25.0),
        samp_sc=np.zeros(5, dtype=np.int64),
        R_over_Rlambda_edges=np.array([0.2, 1.0, 2.0]),
        n_aperture_annuli=1,
        Delta_s_widths=np.array([2.2, 1.65, 1.65, 6.06]),
        z_cov_edges=np.array([0.1, 0.9]),
        lam_cov_edges=np.array([5.0, 400.0]),
        s_mid_list=np.array([1.0]),
        tile_timings={"measure_sky_tile": {"name": "measure_sky_tile", "calls": 1, "total_s": 1.5, "self_s": 1.0}},
    )
    return tile, st, lrm


def test_chan_welford_matches_exact_covariance(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    t0, st0, l0 = _make_synthetic_tile(0, rng, n_rnd=70)
    t1, st1, l1 = _make_synthetic_tile(1, rng, n_rnd=110)

    # Verify HDF5 round-trip on tile 0
    p0 = write_sky_tile_hdf5(tmp_path / "tile_000.h5", t0)
    t0_rt = read_sky_tile_hdf5(p0)
    assert np.allclose(t0_rt.rnd_m2_tot_zl, t0.rnd_m2_tot_zl)

    merged = merge_chan_welford_stats([t0_rt, t1])
    st_all = np.vstack([st0, st1])
    l_all = np.concatenate([l0, l1])

    assert int(merged["rnd_cnt_zl"][0, 0]) == 180
    assert np.allclose(merged["rnd_mean_zl"][0, 0], st_all.mean(axis=0), rtol=1e-12, atol=1e-12)
    assert np.allclose(merged["rnd_cov_tot_zl"][0, 0], np.cov(st_all, rowvar=False), rtol=1e-12, atol=1e-12)
    assert np.isclose(merged["rnd_lrm_var_zl"][0, 0], float(np.var(l_all, ddof=1)), rtol=1e-12)
    expected_c0 = np.cov(st_all, l_all, rowvar=False)[:8, 8]
    assert np.allclose(merged["rnd_c0_tot_zl"][0, 0], expected_c0, rtol=1e-12, atol=1e-12)
