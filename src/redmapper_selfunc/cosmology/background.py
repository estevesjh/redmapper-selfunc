"""CLensPy cosmology façade with explicit h-unit conversions.

Never imports CAMB directly; all power spectra, distances, Tinker (2010) halo bias,
and two-halo correlation functions flow through ``CLensPy``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from clenspy.cosmology import BiasModel, ComovingDistance, PkGrid
from clenspy.halo import TwoHaloTerm
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from redmapper_selfunc.utils.run_config import CosmologyConfig
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]


@dataclass
class CosmologyBundle:
    """Cached CLensPy cosmology objects with explicit h^-1 Mpc accessors.

    Attributes:
        config: Cosmological parameters used to construct this bundle.
        cosmo: Astropy ``FlatLambdaCDM`` instance.
        pk_nl: Nonlinear matter power spectrum grid from CLensPy.
        pk_lin: Linear matter power spectrum grid from CLensPy.
        two_halo: Linear halo-model ``TwoHaloTerm`` from CLensPy.
        bias_model: Tinker (2010) ``BiasModel`` from CLensPy.
        dist_model: ``ComovingDistance`` interpolator from CLensPy.
    """

    config: CosmologyConfig
    cosmo: FlatLambdaCDM
    pk_nl: PkGrid
    pk_lin: PkGrid
    two_halo: TwoHaloTerm
    bias_model: BiasModel
    dist_model: ComovingDistance

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter h = H0 / 100."""
        return self.config.h

    def chi_hiMpc(self, z: FloatArray | float) -> FloatArray:
        """Comoving radial distance chi(z) in h^-1 Mpc."""
        return np.asarray(self.dist_model.chi(z), dtype=np.float64) * self.h

    def dchi_dz_hiMpc(self, z: float) -> float:
        """Comoving radial derivative d chi / dz in h^-1 Mpc per unit z."""
        return float(self.dist_model.dchi_dz(float(z))) * self.h

    def wp_lin_hiMpc(self, R_hiMpc: FloatArray, z_eff: float) -> FloatArray:
        """Linear projected matter correlation w_{p,lin}(R, z) in h^-1 Mpc."""
        r_mpc = np.asarray(R_hiMpc, dtype=np.float64) / self.h
        return np.asarray(self.two_halo.sigma(r_mpc, float(z_eff)), dtype=np.float64) * self.h

    def halo_bias_tinker10(self, M_hiMsun: FloatArray | float, z_eff: float) -> FloatArray:
        """Tinker (2010) halo bias b(M_200m, z) for mass in h^-1 Msun."""
        m_msun = np.atleast_1d(np.asarray(M_hiMsun, dtype=np.float64)) / self.h
        return np.asarray(self.bias_model.bias(m_msun, float(z_eff)), dtype=np.float64).squeeze()


_COSMO_CACHE: dict[tuple[float, float, float, float, float], CosmologyBundle] = {}


@timed
def get_cosmology_bundle(cfg: CosmologyConfig) -> CosmologyBundle:
    """Return a cached ``CosmologyBundle`` for the given cosmological parameters."""
    key = (
        round(cfg.H0, 6),
        round(cfg.Omega_m0, 6),
        round(cfg.Omega_b0, 6),
        round(cfg.sigma_8, 6),
        round(cfg.n_s, 6),
    )
    cached = _COSMO_CACHE.get(key)
    if cached is not None:
        return cached

    cosmo = FlatLambdaCDM(H0=cfg.H0, Om0=cfg.Omega_m0, Ob0=cfg.Omega_b0)
    object.__setattr__(cosmo, "sigma8", float(cfg.sigma_8))
    object.__setattr__(cosmo, "n_s", float(cfg.n_s))
    pk_nl = PkGrid(cosmo=cosmo, nonlinear=True)
    pk_lin = PkGrid(cosmo=cosmo, nonlinear=False)
    two_halo = TwoHaloTerm(pk_lin.k, pk_lin.pk, zvec=pk_lin.z)
    bias_model = BiasModel(k=pk_lin.k, P=pk_lin.pk[0], cosmo=cosmo)
    dist_model = ComovingDistance(cosmo)

    bundle = CosmologyBundle(
        config=cfg,
        cosmo=cosmo,
        pk_nl=pk_nl,
        pk_lin=pk_lin,
        two_halo=two_halo,
        bias_model=bias_model,
        dist_model=dist_model,
    )
    _COSMO_CACHE[key] = bundle
    return bundle


def halo_bias_spline_lambda_1h(
    bundle: CosmologyBundle,
    z_eff: float,
    *,
    M_pivot_hiMsun: float = 1.15e14,
) -> tuple[CubicSpline, float, float]:
    """Build a CubicSpline of relative halo bias b(lambda_1h)/b(20) vs ln(lambda_1h).

    Returns:
        Tuple ``(bh_spline_l1h, bh_20, beta_bh)``.
    """
    bh_20 = float(bundle.halo_bias_tinker10(M_pivot_hiMsun, z_eff))
    bh_lo = float(bundle.halo_bias_tinker10(1.0e14, z_eff))
    bh_hi = float(bundle.halo_bias_tinker10(4.0e14, z_eff))
    beta_bh = float(math.log(bh_hi / bh_lo) / math.log(4.0))

    l1_grid = np.geomspace(1.0, 350.0, 64)
    m_grid_hi = M_pivot_hiMsun * (l1_grid / 20.0)
    bh_grid = np.asarray(bundle.halo_bias_tinker10(m_grid_hi, z_eff), dtype=np.float64)
    spline = CubicSpline(np.log(l1_grid), bh_grid / max(bh_20, 1e-6), extrapolate=True)
    return spline, bh_20, beta_bh


def nfw_projected_f_and_g(X: FloatArray | float) -> tuple[FloatArray, FloatArray]:
    """Projected 2D NFW profile f(X) and enclosed integral g(X) = int_0^X x f(x) dx."""
    x_arr = np.maximum(np.asarray(X, dtype=np.float64), 1e-6)
    gt = x_arr > 1.0 + 1e-5
    lt = x_arr < 1.0 - 1e-5

    x_gt = np.where(gt, x_arr, 2.0)
    sq_gt = np.sqrt(np.maximum(x_gt * x_gt - 1.0, 1e-12))
    ac_gt = np.arccos(np.clip(1.0 / x_gt, -1.0, 1.0)) / sq_gt
    f_gt = (1.0 - ac_gt) / np.maximum(x_gt * x_gt - 1.0, 1e-12)
    g_gt = np.log(x_gt / 2.0) + ac_gt

    x_lt = np.where(lt, x_arr, 0.5)
    sq_lt = np.sqrt(np.maximum(1.0 - x_lt * x_lt, 1e-12))
    ach_lt = np.arccosh(np.maximum(1.0 / x_lt, 1.0)) / sq_lt
    f_lt = (1.0 - ach_lt) / np.minimum(x_lt * x_lt - 1.0, -1e-12)
    g_lt = np.log(x_lt / 2.0) + ach_lt

    f = np.where(gt, f_gt, np.where(lt, f_lt, 1.0 / 3.0))
    g = np.where(gt, g_gt, np.where(lt, g_lt, math.log(0.5) + 1.0))
    return f, np.maximum(g, 1e-12)
