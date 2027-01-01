"""Unit tests for strictly blind 3D host recovery (Layer 3: selection/host_recovery.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from pydantic import ValidationError
from scipy.special import ndtr

from redmapper_selfunc.cosmology.background import get_cosmology_bundle
from redmapper_selfunc.selection.host_recovery import (
    HostRecoveryConfig,
    MiscenteringConfig,
    RedFractionConfig,
    SatelliteProfileConfig,
    SkyMaskAttenuationConfig,
    evaluate_host_recovery_mean,
    evaluate_host_richness_exceedance,
    projected_satellite_profile,
    satellite_scale_radius_from_halo_mass,
)
from redmapper_selfunc.selection.neighbor_overlap import (
    NeighborOverlapConfig,
    compute_neighbor_overlap_loss_distribution,
)
from redmapper_selfunc.survey.color_coordinate import ColorStretchCoordinate
from redmapper_selfunc.utils.run_config import CosmologyConfig


def _linear_color_coord(sigma_c: float = 0.025) -> ColorStretchCoordinate:
    z_grid = np.linspace(0.10, 0.85, 76, dtype=np.float64)
    sig_grid = np.full_like(z_grid, sigma_c)
    return ColorStretchCoordinate.from_arrays(z_grid, sig_grid, z_ref=0.10)


def test_extra_forbid_rejects_truth_keys_on_all_host_recovery_configs() -> None:
    """Every host-recovery Pydantic schema enforces extra='forbid'."""
    with pytest.raises(ValidationError):
        SatelliteProfileConfig.model_validate({"M200m": 1.0e14})
    with pytest.raises(ValidationError):
        RedFractionConfig.model_validate({"truth_red_frac": 0.8})
    with pytest.raises(ValidationError):
        MiscenteringConfig.model_validate({"halo_center_ra": 12.0})
    with pytest.raises(ValidationError):
        SkyMaskAttenuationConfig.model_validate({"true_fmask": 0.05})
    with pytest.raises(ValidationError):
        HostRecoveryConfig.model_validate({"lam_tr": 30.0})


def test_host_recovery_monotonicity_in_roff_and_delta_z() -> None:
    """A_lambda^3D drops monotonically with R_off and |Delta z|, and is symmetric in +/- Delta s."""
    coord = _linear_color_coord(sigma_c=0.025)
    cfg = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
    )

    r_offs = np.array([0.0, 0.15, 0.35, 0.65, 1.0], dtype=np.float64)
    a_roff = evaluate_host_recovery_mean(
        lambda_tr=35.0,
        z_eff=0.40,
        lambda_cut=20.0,
        cfg=cfg,
        R_off_phys_hiMpc=r_offs,
        delta_z=0.0,
        color_coord=coord,
    )
    assert a_roff.shape == r_offs.shape
    assert np.all((a_roff >= 0.0) & (a_roff <= 1.0))
    assert np.all(np.diff(a_roff) < 0.0)

    dz_pos = np.array([0.0, 0.015, 0.035, 0.06, 0.10], dtype=np.float64)
    a_dz_pos = evaluate_host_recovery_mean(
        lambda_tr=35.0,
        z_eff=0.40,
        lambda_cut=20.0,
        cfg=cfg,
        R_off_phys_hiMpc=0.0,
        delta_z=dz_pos,
        color_coord=coord,
    )
    a_dz_neg = evaluate_host_recovery_mean(
        lambda_tr=35.0,
        z_eff=0.40,
        lambda_cut=20.0,
        cfg=cfg,
        R_off_phys_hiMpc=0.0,
        delta_z=-dz_pos,
        color_coord=coord,
    )
    assert np.all(np.diff(a_dz_pos) < 0.0)
    assert np.allclose(a_dz_pos, a_dz_neg, rtol=1e-12, atol=1e-12)


def test_host_recovery_exact_delta_and_gaussian_limits() -> None:
    """Exceedance recovers exact Heaviside step (sigma=0) and exact Gaussian CDF (sigma_coh>0)."""
    coord = _linear_color_coord(sigma_c=0.025)
    base_kwargs = dict(
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
        include_binomial_scatter=False,
        use_photoz_scatter=False,
    )
    cfg_delta = HostRecoveryConfig(sigma_coh=0.0, **base_kwargs)
    a0 = float(evaluate_host_recovery_mean(40.0, 0.40, 20.0, cfg_delta, color_coord=coord))
    mu_1h = 40.0 * a0

    deficits = np.array([-5.0, 0.0, mu_1h - 2.0, mu_1h - 1e-4, mu_1h + 1e-4, mu_1h + 5.0])
    p_delta = evaluate_host_richness_exceedance(deficits, 40.0, 0.40, 20.0, cfg_delta, color_coord=coord)
    expected_delta = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert np.allclose(p_delta, expected_delta, atol=1e-12)

    sigma_coh = 0.15
    cfg_gauss = HostRecoveryConfig(sigma_coh=sigma_coh, **base_kwargs)
    deficits_g = np.array([-3.0, 0.0, 10.0, mu_1h, mu_1h + 4.0, mu_1h + 12.0])
    p_gauss = evaluate_host_richness_exceedance(deficits_g, 40.0, 0.40, 20.0, cfg_gauss, color_coord=coord)
    expected_gauss = np.where(
        deficits_g <= 0.0,
        1.0,
        ndtr((mu_1h - deficits_g) / (sigma_coh * mu_1h)),
    )
    assert np.allclose(p_gauss, expected_gauss, rtol=1e-12, atol=1e-12)


def test_sky_mask_retention_scaling_and_lognormal_attenuation() -> None:
    """Footprint retention f_ret scales exceedance linearly; negative mu_ln_m lowers recovery."""
    coord = _linear_color_coord(sigma_c=0.025)
    deficits = np.linspace(-2.0, 45.0, 30)

    cfg_unmasked = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
        use_photoz_scatter=False,
    )
    cfg_ret_only = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=True, mu_ln_m=0.0, sigma_ln_m=0.0, f_ret=0.84),
        use_photoz_scatter=False,
    )
    cfg_attenuated = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=True, mu_ln_m=-0.08, sigma_ln_m=0.04, f_ret=0.84),
        use_photoz_scatter=False,
    )

    p_unmasked = evaluate_host_richness_exceedance(deficits, 35.0, 0.40, 20.0, cfg_unmasked, color_coord=coord)
    p_ret = evaluate_host_richness_exceedance(deficits, 35.0, 0.40, 20.0, cfg_ret_only, color_coord=coord)
    p_att = evaluate_host_richness_exceedance(deficits, 35.0, 0.40, 20.0, cfg_attenuated, color_coord=coord)

    assert np.allclose(p_ret, 0.84 * p_unmasked, rtol=1e-12, atol=1e-12)
    assert p_ret[0] == pytest.approx(0.84, abs=1e-12)
    # Negative mu_ln_m strictly reduces exceedance around the transition region.
    mid = (deficits > 15.0) & (deficits < 32.0)
    assert np.all(p_att[mid] < p_ret[mid])


def test_neighbor_overlap_reduces_host_exceedance() -> None:
    """Enabling Analytic Delta s neighbor overlap strictly lowers host exceedance probability."""
    coord = _linear_color_coord(sigma_c=0.025)

    def _phi_ob(lam: np.ndarray) -> np.ndarray:
        return 3.0e-4 * np.power(lam / 20.0, -2.0) * np.exp(-lam / 45.0)

    ov_none = compute_neighbor_overlap_loss_distribution(
        z=0.40,
        lambda_host_grid=np.array([15.0, 30.0, 60.0]),
        phi_obs_dndlnlam_dV=_phi_ob,
        color_coord=coord,
        config=NeighborOverlapConfig(mode="none"),
    )
    ov_perc = compute_neighbor_overlap_loss_distribution(
        z=0.40,
        lambda_host_grid=np.array([15.0, 30.0, 60.0]),
        phi_obs_dndlnlam_dV=_phi_ob,
        color_coord=coord,
        config=NeighborOverlapConfig(mode="percolation"),
    )

    cfg = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="external_gamma_prior", f_mis=0.20, tau_mis=0.18),
        sky_mask=SkyMaskAttenuationConfig(enabled=True, f_ret=0.95),
    )
    deficits = np.linspace(5.0, 35.0, 15)
    p_iso = evaluate_host_richness_exceedance(
        deficits, 30.0, 0.40, 20.0, cfg, color_coord=coord, overlap_result=ov_none
    )
    p_ov = evaluate_host_richness_exceedance(
        deficits, 30.0, 0.40, 20.0, cfg, color_coord=coord, overlap_result=ov_perc
    )
    assert np.all(p_ov <= p_iso + 1e-12)
    assert float(np.mean(p_ov)) < float(np.mean(p_iso))


def test_einasto_measured_red_fraction_self_calibrated_core_and_clenspy_helper() -> None:
    """Einasto profile, measured f_red table, self_calibrated_core, and CLensPy helper all run cleanly."""
    r_test = np.array([0.05, 0.25, 0.50, 1.50])
    sig_ein = projected_satellite_profile(
        r_test, r_s_phys_hiMpc=0.25, r_trunc_phys_hiMpc=1.0, profile_type="einasto", einasto_alpha=0.20
    )
    assert sig_ein[0] > sig_ein[1] > sig_ein[2] > 0.0
    assert sig_ein[3] == 0.0

    cfg = HostRecoveryConfig(
        satellite_profile=SatelliteProfileConfig(profile_type="einasto", einasto_alpha=0.22),
        red_fraction=RedFractionConfig(
            mode="measured_table",
            r_grid_phys_hiMpc=[0.0, 0.3, 0.8, 1.5],
            f_red_values=[0.95, 0.88, 0.78, 0.68],
        ),
        miscentering=MiscenteringConfig(
            mode="self_calibrated_core",
            f_mis=0.25,
            core_offset_phys_hiMpc=0.14,
        ),
    )
    a_val = float(evaluate_host_recovery_mean(30.0, 0.40, 20.0, cfg))
    assert 0.3 < a_val < 1.0

    # Optional CLensPy mass -> r_{s,sat} helper works with CosmologyBundle and Astropy FlatLambdaCDM.
    masses = np.array([1.0e14, 5.0e14], dtype=np.float64)
    bundle = get_cosmology_bundle(CosmologyConfig())
    rs_bundle = satellite_scale_radius_from_halo_mass(masses, z_eff=0.40, cosmo_bundle=bundle)
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.30, Ob0=0.048)
    rs_astropy = satellite_scale_radius_from_halo_mass(masses, z_eff=0.40, cosmo=cosmo)
    assert rs_bundle.shape == (2,)
    assert rs_bundle[1] > rs_bundle[0] > 0.0
    assert np.all(rs_astropy > 0.0)


def test_host_recovery_redmapper_protocol_path_guards_inf_bkg() -> None:
    """Live redMaPPer parfile + bkgfile protocol path guards +inf cells cleanly."""

    class _MockCfg:
        rsig = 0.05
        chisq_max = 20.0
        limmag_catalog = 23.5
        lval_reference = 0.2

    class _MockPar:
        alpha = -1.0
        ncol = 3
        lumnorm = np.full((4, 4), 1.0, dtype=np.float64)

        def mstar(self, z: float) -> float:
            return 19.2 + 2.0 * (z - 0.3)

        def lumrefmagindex(self, maxmag: float) -> int:
            return 1

        def zindex(self, z: float) -> int:
            return 1

    class _MockBkg:
        def sigma_g_lookup(self, z: float, chisq: np.ndarray, refmag: np.ndarray) -> np.ndarray:
            out = 0.5 * np.exp(-0.1 * chisq) * np.power(10.0, 0.2 * (refmag - 19.0))
            # Inject +inf sentinel in bright cells as real redMaPPer bkgfile does.
            return np.where(refmag < 17.0, np.inf, out)

    cfg = HostRecoveryConfig(
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
        n_mag_quad=8,
    )
    a_val = float(
        evaluate_host_recovery_mean(
            35.0,
            0.35,
            20.0,
            cfg,
            rm_cfg=_MockCfg(),
            zredstr=_MockPar(),
            bkg=_MockBkg(),
            da_hiMpc=700.0,
        )
    )
    assert math.isfinite(a_val)
    assert 0.1 < a_val <= 1.03


def test_bright_inf_background_sentinel_yields_unit_membership_and_physical_z_truncation() -> None:
    """+inf bright-end bkgfile sentinels map to b_phys = 0 => p_mem = 1; r_trunc scales as (1+z)^-1."""

    class _MockCfg:
        rsig = 0.05
        chisq_max = 20.0
        limmag_catalog = 24.5
        lval_reference = 0.2

    class _MockPar:
        alpha = -1.0
        ncol = 3
        lumnorm = np.full((4, 4), 1.0, dtype=np.float64)

        def mstar(self, z: float) -> float:
            return 19.0 + 1.5 * (z - 0.3)

        def lumrefmagindex(self, maxmag: float) -> int:
            return 1

        def zindex(self, z: float) -> int:
            return 1

    class _AllInfBkg:
        def sigma_g_lookup(self, z: float, chisq: np.ndarray, refmag: np.ndarray) -> np.ndarray:
            return np.full_like(chisq, np.inf, dtype=np.float64)

    class _ZeroBkg:
        def sigma_g_lookup(self, z: float, chisq: np.ndarray, refmag: np.ndarray) -> np.ndarray:
            return np.zeros_like(chisq, dtype=np.float64)

    cfg_zero_bkg = HostRecoveryConfig(
        satellite_profile=SatelliteProfileConfig(r_trunc_phys_hiMpc=0.25),
        red_fraction=RedFractionConfig(f_red_center=1.0, f_red_outer=1.0, z_slope=0.0),
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
        n_mag_quad=12,
    )
    a_inf_bkg = float(
        evaluate_host_recovery_mean(
            35.0,
            0.35,
            20.0,
            cfg_zero_bkg,
            rm_cfg=_MockCfg(),
            zredstr=_MockPar(),
            bkg=_AllInfBkg(),
            da_hiMpc=700.0,
        )
    )
    a_zero_bkg = float(
        evaluate_host_recovery_mean(
            35.0,
            0.35,
            20.0,
            cfg_zero_bkg,
            rm_cfg=_MockCfg(),
            zredstr=_MockPar(),
            bkg=_ZeroBkg(),
            da_hiMpc=700.0,
        )
    )
    # +inf bright-end sentinels map identically to b_phys = 0 => p_mem = 1 (never 0), capped at 1.03.
    assert a_inf_bkg == pytest.approx(a_zero_bkg, rel=1e-12, abs=1e-12)
    assert 0.90 < a_inf_bkg <= 1.03

    # Physical R_200m truncation scaling: r_trunc(z) proportional to (1 + z)^(-1) by default.
    sat_cfg = SatelliteProfileConfig()
    rt_lo = sat_cfg.truncation_radius_phys_hiMpc(35.0, z_eff=0.20)
    rt_hi = sat_cfg.truncation_radius_phys_hiMpc(35.0, z_eff=0.60)
    assert rt_hi / rt_lo == pytest.approx((1.60 / 1.20) ** (-1.0), rel=1e-12)

    cfg_z_test = HostRecoveryConfig(
        red_fraction=RedFractionConfig(f_red_center=0.90, f_red_outer=0.90, z_slope=0.0),
        miscentering=MiscenteringConfig(mode="none"),
        sky_mask=SkyMaskAttenuationConfig(enabled=False),
    )
    a_lo_z = float(evaluate_host_recovery_mean(35.0, 0.20, 20.0, cfg_z_test))
    a_hi_z = float(evaluate_host_recovery_mean(35.0, 0.60, 20.0, cfg_z_test))
    # Smaller physical halo at higher redshift is better contained inside fixed physical R_cut.
    assert a_hi_z > a_lo_z
