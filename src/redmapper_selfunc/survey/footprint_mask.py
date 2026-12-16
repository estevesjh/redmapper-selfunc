"""Sky-mask visibility, unit-sphere randoms, and smatch-based annular fracgood.

Uses ``esheldon/smatch`` exclusively for all RA/Dec angular matching.
"""

from __future__ import annotations

import math

import hpgeom as hpg
import numpy as np
import smatch
from numpy.typing import NDArray

from redmapper_selfunc.survey.aperture import annular_areas_hiMpc2, effective_ring_bounds_hiMpc
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def smatch_nside_for_radius(theta_max_deg: float) -> int:
    """Choose an ``smatch`` HEALPix nside tuned to avoid hash explosion at large radii."""
    if theta_max_deg >= 2.5:
        return 64
    if theta_max_deg >= 1.0:
        return 128
    if theta_max_deg >= 0.5:
        return 256
    if theta_max_deg >= 0.25:
        return 512
    return 1024


def lookup_zmask(
    ra_deg: FloatArray,
    dec_deg: FloatArray,
    zm_hpix: IntArray,
    zm_fg: FloatArray,
    zm_zmax: FloatArray,
    zm_nside: int,
    zm_nest: bool,
) -> tuple[FloatArray, FloatArray]:
    """Look up center visibility ``fracgood`` and depth ``z_max`` from a sorted zmask."""
    ip = hpg.angle_to_pixel(zm_nside, ra_deg, dec_deg, nest=zm_nest)
    pos = np.searchsorted(zm_hpix, ip)
    safe = np.minimum(pos, max(len(zm_hpix) - 1, 0))
    ok = (len(zm_hpix) > 0) & (pos < len(zm_hpix)) & (zm_hpix[safe] == ip)
    fg = np.where(ok, zm_fg[safe].astype(np.float64), 0.0)
    zmax = np.where(ok, zm_zmax[safe].astype(np.float64), 0.0)
    return fg, zmax


@timed
def sample_unit_sphere_randoms_tile(
    hp8_pixel: int,
    n_target: int,
    fp_z: FloatArray,
    fp_lam: FloatArray,
    zm_hpix: IntArray,
    zm_fg: FloatArray,
    zm_zmax: FloatArray,
    zm_nside: int,
    zm_nest: bool,
    rng: np.random.Generator,
    *,
    random_fracgood_min: float = 0.85,
    min_zmax_override: float | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Draw ``n_target`` uniform S^2 random sightlines inside HEALPix ``nside=8`` tile."""
    if n_target <= 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty

    ra_c, dec_c = hpg.pixel_to_angle(8, int(hp8_pixel), nest=True)
    ra_cr, dec_cr = math.radians(float(ra_c)), math.radians(float(dec_c))
    c_vec = np.array(
        [
            math.cos(dec_cr) * math.cos(ra_cr),
            math.cos(dec_cr) * math.sin(ra_cr),
            math.sin(dec_cr),
        ],
        dtype=np.float64,
    )
    cos_cap = math.cos(math.radians(float(hpg.max_pixel_radius(8, degrees=True)) + 0.8))

    out_ra: list[FloatArray] = []
    out_dec: list[FloatArray] = []
    out_z: list[FloatArray] = []
    out_lam: list[FloatArray] = []
    out_fg: list[FloatArray] = []
    got = 0
    while got < n_target:
        n_need = n_target - got
        n_draw = min(max(int(n_need * 350), 250_000), 12_000_000)
        v = rng.normal(size=(n_draw, 3))
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        u_vec = v / norm

        in_cap = (u_vec @ c_vec) >= cos_cap
        u_vec = u_vec[in_cap]
        if len(u_vec) == 0:
            continue

        ra: FloatArray = np.degrees(np.arctan2(u_vec[:, 1], u_vec[:, 0])) % 360.0
        dec: FloatArray = np.degrees(np.arcsin(np.clip(u_vec[:, 2], -1.0, 1.0)))
        p8 = hpg.angle_to_pixel(8, ra, dec, nest=True)
        in_tile = p8 == hp8_pixel
        if not np.any(in_tile):
            continue
        ra = np.asarray(ra[in_tile], dtype=np.float64)
        dec = np.asarray(dec[in_tile], dtype=np.float64)

        fg, zmax = lookup_zmask(ra, dec, zm_hpix, zm_fg, zm_zmax, zm_nside, zm_nest)
        r_z: FloatArray
        r_lam: FloatArray
        if min_zmax_override is not None:
            ok_mask = (fg >= random_fracgood_min) & (rng.uniform(size=len(fg)) < fg) & (zmax > min_zmax_override)
            if not np.any(ok_mask):
                continue
            ra = np.asarray(ra[ok_mask], dtype=np.float64)
            dec = np.asarray(dec[ok_mask], dtype=np.float64)
            fg = np.asarray(fg[ok_mask], dtype=np.float64)
            r_z = np.full(len(ra), min_zmax_override, dtype=np.float64)
            r_lam = np.full(len(ra), 20.0, dtype=np.float64)
        else:
            d_idx = rng.integers(0, len(fp_z), size=len(ra))
            r_z = fp_z[d_idx]
            r_lam = fp_lam[d_idx]
            ok_mask = (fg >= random_fracgood_min) & (rng.uniform(size=len(fg)) < fg) & (zmax > r_z)
            if not np.any(ok_mask):
                continue
            ra = np.asarray(ra[ok_mask], dtype=np.float64)
            dec = np.asarray(dec[ok_mask], dtype=np.float64)
            r_z = np.asarray(r_z[ok_mask], dtype=np.float64)
            r_lam = np.asarray(r_lam[ok_mask], dtype=np.float64)
            fg = np.asarray(fg[ok_mask], dtype=np.float64)

        out_ra.append(ra)
        out_dec.append(dec)
        out_z.append(r_z)
        out_lam.append(r_lam)
        out_fg.append(fg)
        got += len(ra)

    return (
        np.concatenate(out_ra)[:n_target],
        np.concatenate(out_dec)[:n_target],
        np.concatenate(out_z)[:n_target],
        np.concatenate(out_lam)[:n_target],
        np.concatenate(out_fg)[:n_target],
    )


@timed
def compute_annular_fracgood(
    c_ra_deg: FloatArray,
    c_dec_deg: FloatArray,
    c_chi_hiMpc: FloatArray,
    c_rlam_hiMpc: FloatArray,
    c_fg_cen: FloatArray,
    cp_ra_deg: FloatArray,
    cp_dec_deg: FloatArray,
    cp_fg: FloatArray,
    *,
    x_edges: FloatArray,
    R_min_hiMpc: float = 0.20,
    R_max_hiMpc: float = 30.00,
    min_unmasked_pixels: float = 4.0,
    mask_nside: int = 1024,
) -> tuple[FloatArray, FloatArray]:
    """Compute unmasked effective annular area [h^-2 Mpc^2] and visibility ``fracgood`` via ``smatch``.

    Uses dynamic upper angular-radius binning so low-z clusters are never silently skipped.
    """
    n_cls = len(c_ra_deg)
    n_rings = len(x_edges) - 1
    r_lo, r_hi, valid = effective_ring_bounds_hiMpc(c_rlam_hiMpc, x_edges, R_min_hiMpc, R_max_hiMpc)
    area_nom = annular_areas_hiMpc2(r_lo, r_hi, valid)
    f_good = np.repeat(c_fg_cen[:, None], n_rings, axis=1)

    if n_cls == 0 or len(cp_ra_deg) == 0:
        area_eff = np.where(valid, area_nom * np.maximum(f_good, 0.05), 0.0)
        return area_eff, f_good

    theta_cls = np.degrees(np.max(r_hi, axis=1) / np.maximum(c_chi_hiMpc, 1.0))
    theta_top = max(float(np.max(theta_cls)) + 0.1, 10.0)
    theta_bins = [(0.0, 0.40), (0.40, 0.80), (0.80, 1.50), (1.50, 2.50), (2.50, theta_top)]

    cnt = np.zeros((n_cls, n_rings), dtype=np.int64)
    wsum = np.zeros((n_cls, n_rings), dtype=np.float64)

    for tlo, thi in theta_bins:
        bm = np.where((theta_cls >= tlo) & (theta_cls < thi))[0]
        if len(bm) == 0:
            continue
        theta_max = float(np.max(theta_cls[bm])) * 1.02
        ns = smatch_nside_for_radius(theta_max)
        pairs = smatch.match(
            c_ra_deg[bm], c_dec_deg[bm], theta_max, cp_ra_deg, cp_dec_deg, nside=ns, maxmatch=0
        )
        if len(pairs) == 0:
            continue
        ci = bm[pairs["i1"]]
        pi = pairs["i2"]
        r_pair = c_chi_hiMpc[ci] * np.arccos(np.clip(pairs["cosdist"], -1.0, 1.0))
        ok = (r_pair > R_min_hiMpc) & (r_pair <= R_max_hiMpc)
        if not np.any(ok):
            continue
        ci_o = ci[ok]
        pi_o = pi[ok]
        x_pair = r_pair[ok] / c_rlam_hiMpc[ci_o]
        xb = np.searchsorted(x_edges, x_pair, side="right") - 1
        in_x = (xb >= 0) & (xb < n_rings)
        if not np.any(in_x):
            continue
        idx = ci_o[in_x] * n_rings + xb[in_x]
        cnt += np.bincount(idx, minlength=n_cls * n_rings).reshape(n_cls, n_rings)
        wsum += np.bincount(idx, weights=cp_fg[pi_o[in_x]], minlength=n_cls * n_rings).reshape(n_cls, n_rings)

    pix_area_sr = 4.0 * math.pi / (12.0 * float(mask_nside ** 2))
    area_pix_com = (c_chi_hiMpc[:, None] ** 2) * pix_area_sr
    n_pix_nom = area_nom / np.maximum(area_pix_com, 1e-12)
    resolved = valid & (n_pix_nom >= float(min_unmasked_pixels))
    has = cnt > 0
    f_good[resolved] = np.clip(wsum[resolved] / n_pix_nom[resolved], 0.0, 1.0)
    unres_has = valid & (~resolved) & has
    f_good[unres_has] = wsum[unres_has] / cnt[unres_has]

    area_eff = np.where(valid, area_nom * np.maximum(f_good, 0.05), 0.0)
    return area_eff, f_good
