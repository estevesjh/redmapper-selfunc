"""CLensPy cosmology façade with explicit h-unit conversions.

Never imports CAMB directly; all power spectra, distances, Tinker (2010) halo bias,
and linear/nonlinear matter correlation functions flow through ``CLensPy``.

Note:
    Every helper in this module evaluates cosmological quantities in a fixed
    **fiducial** flat-LCDM cosmology specified by ``CosmologyConfig`` or an
    ``astropy.cosmology.FlatLambdaCDM`` instance. When varying cosmological
    parameters inside an inference likelihood, re-instantiate the bundle live
    at each trial cosmology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from clenspy.cosmology import BiasModel, ComovingDistance, PkGrid
from clenspy.halo import TwoHaloTerm
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from redmapper_selfunc.utils.run_config import CosmologyConfig
from redmapper_selfunc.utils.timing import timed

FloatArray = NDArray[np.float64]

# Critical density at z = 0 in (h^-1 Msun) / (h^-1 Mpc)^3 (PDG / Astropy standard).
_RHO_CRIT0_HI_MSUN_PER_MPC3: float = 2.77536627e11


@dataclass
class CosmologyBundle:
    """Cached CLensPy cosmology objects with explicit h^-1 Mpc accessors.

    All methods evaluate quantities in this bundle's fixed fiducial flat-LCDM
    cosmology. Re-construct the bundle for each trial cosmology when sampling
    cosmological parameters.

    Attributes:
        config: Cosmological parameters used to construct this bundle.
        cosmo: Astropy ``FlatLambdaCDM`` instance.
        pk_nl: Nonlinear matter power spectrum grid from CLensPy.
        pk_lin: Linear matter power spectrum grid from CLensPy.
        two_halo: Linear halo-model ``TwoHaloTerm`` from CLensPy.
        two_halo_nonlinear: Nonlinear halo-model ``TwoHaloTerm`` from CLensPy.
        bias_model: Tinker (2010) ``BiasModel`` from CLensPy.
        dist_model: ``ComovingDistance`` interpolator from CLensPy.
    """

    config: CosmologyConfig
    cosmo: FlatLambdaCDM
    pk_nl: PkGrid
    pk_lin: PkGrid
    two_halo: TwoHaloTerm
    two_halo_nonlinear: TwoHaloTerm
    bias_model: BiasModel
    dist_model: ComovingDistance
    _xi_cache: dict[tuple[float, bool], TwoHaloTerm] = field(default_factory=dict, repr=False)

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter h = H0 / 100 in the fiducial cosmology."""
        return self.config.h

    def chi_hiMpc(self, z: FloatArray | float) -> FloatArray:
        """Comoving radial distance chi(z) in h^-1 Mpc (fiducial cosmology)."""
        return np.asarray(self.dist_model.chi(z), dtype=np.float64) * self.h

    def da_hiMpc(self, z: FloatArray | float) -> FloatArray:
        """Angular diameter distance D_A(z) = chi(z) / (1 + z) in h^-1 Mpc."""
        z_arr = np.asarray(z, dtype=np.float64)
        return self.chi_hiMpc(z_arr) / (1.0 + z_arr)

    def dchi_dz_hiMpc(self, z: float) -> float:
        """Comoving radial derivative d chi / dz in h^-1 Mpc per unit z (fiducial cosmology)."""
        return float(self.dist_model.dchi_dz(float(z))) * self.h

    def wp_lin_hiMpc(self, R_hiMpc: FloatArray, z_eff: float) -> FloatArray:
        """Linear projected matter correlation w_{p,lin}(R, z) in h^-1 Mpc (fiducial cosmology)."""
        r_mpc = np.asarray(R_hiMpc, dtype=np.float64) / self.h
        return np.asarray(self.two_halo.sigma(r_mpc, float(z_eff)), dtype=np.float64) * self.h

    def xi_mm_hiMpc(
        self,
        r_hiMpc: FloatArray,
        z_eff: float,
        *,
        nonlinear: bool = True,
    ) -> FloatArray:
        """3D matter correlation function xi_mm(r, z) at comoving r in h^-1 Mpc.

        Evaluated via CLensPy ``TwoHaloTerm`` using either the nonlinear (Halofit)
        or linear matter power spectrum in the bundle's fiducial cosmology.
        """
        z_key = round(float(z_eff), 6)
        key = (z_key, bool(nonlinear))
        th = self._xi_cache.get(key)
        if th is None:
            pk_grid = self.pk_nl if nonlinear else self.pk_lin
            pk_z = pk_grid(pk_grid.k, z=z_key)
            th = TwoHaloTerm(pk_grid.k, pk_z, zvec=z_key)
            self._xi_cache[key] = th
        r_arr = np.asarray(r_hiMpc, dtype=np.float64)
        r_mpc = np.clip(r_arr / self.h, 0.05, 450.0)
        return np.asarray(th.xi(r_mpc.ravel(), z_key), dtype=np.float64).reshape(r_arr.shape)

    def xi_mm_3d_hiMpc(
        self,
        r_hiMpc: FloatArray | float,
        z_eff: float,
        power_spectrum: Literal["nonlinear", "linear"] = "nonlinear",
    ) -> FloatArray:
        """3D matter correlation function xi_mm(r, z) for comoving r in h^-1 Mpc.

        Evaluates ``CLensPy``'s FFTLog ``TwoHaloTerm.xi`` in this bundle's
        fiducial cosmology using either the nonlinear (Halofit) or linear
        ``PkGrid``. Input array shapes are preserved.
        """
        if power_spectrum == "nonlinear":
            term = self.two_halo_nonlinear
        elif power_spectrum == "linear":
            term = self.two_halo
        else:
            raise ValueError(
                f"Unsupported power_spectrum={power_spectrum!r}; expected 'nonlinear' or 'linear'."
            )

        r_arr = np.asarray(r_hiMpc, dtype=np.float64)
        orig_shape = r_arr.shape
        r_mpc_flat = np.maximum(r_arr.ravel() / self.h, 1.0e-4)
        xi_flat = np.asarray(term.xi(r_mpc_flat, float(z_eff)), dtype=np.float64)
        return xi_flat.reshape(orig_shape)

    def r200m_comoving_hiMpc(
        self,
        M_200m_hiMsun: FloatArray | float,
        z_eff: float | None = None,
    ) -> FloatArray:
        """Comoving spherical-overdensity radius R_200m(M_200m) in h^-1 Mpc.

        Evaluated in the bundle's fiducial cosmology (redshift-independent in
        comoving coordinates; ``z_eff`` is accepted for API compatibility).
        """
        m_arr = np.asarray(M_200m_hiMsun, dtype=np.float64)
        if np.any(m_arr <= 0.0):
            raise ValueError(f"M_200m_hiMsun must be positive, got min={float(np.min(m_arr))}")
        if z_eff is not None and np.ndim(m_arr) == 0:
            z_f = float(z_eff)
            rho_m_z = float(self.cosmo.Om(z_f) * self.cosmo.critical_density(z_f).to("Msun / Mpc^3").value)
            m_msun = float(m_arr) / self.h
            r_phys_mpc = float((3.0 * m_msun / (4.0 * math.pi * 200.0 * rho_m_z)) ** (1.0 / 3.0))
            return np.asarray(r_phys_mpc * (1.0 + z_f) * self.h, dtype=np.float64)
        rho_m0 = self.config.Omega_m0 * _RHO_CRIT0_HI_MSUN_PER_MPC3
        return np.asarray(np.cbrt(3.0 * np.maximum(m_arr, 1.0e8) / (4.0 * math.pi * 200.0 * rho_m0)), dtype=np.float64)

    def halo_bias_tinker10(self, M_hiMsun: FloatArray | float, z_eff: float) -> FloatArray:
        """Tinker (2010) halo bias b(M_200m, z) for mass in h^-1 Msun (fiducial cosmology)."""
        m_msun = np.atleast_1d(np.asarray(M_hiMsun, dtype=np.float64)) / self.h
        return np.asarray(self.bias_model.bias(m_msun, float(z_eff)), dtype=np.float64).squeeze()


_COSMO_CACHE: dict[tuple[float, float, float, float, float], CosmologyBundle] = {}


@timed
def get_cosmology_bundle(cfg: CosmologyConfig) -> CosmologyBundle:
    """Return a cached ``CosmologyBundle`` for the given fiducial cosmological parameters.

    Args:
        cfg: Flat-LCDM cosmological parameters.

    Returns:
        Cached ``CosmologyBundle`` backed by ``CLensPy`` (linear and nonlinear
        ``PkGrid``, ``TwoHaloTerm``, Tinker 2010 ``BiasModel``, and
        ``ComovingDistance``).
    """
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
    two_halo_nonlinear = TwoHaloTerm(pk_nl.k, pk_nl.pk, zvec=pk_nl.z)
    bias_model = BiasModel(k=pk_lin.k, P=pk_lin.pk[0], cosmo=cosmo)
    dist_model = ComovingDistance(cosmo)

    bundle = CosmologyBundle(
        config=cfg,
        cosmo=cosmo,
        pk_nl=pk_nl,
        pk_lin=pk_lin,
        two_halo=two_halo,
        two_halo_nonlinear=two_halo_nonlinear,
        bias_model=bias_model,
        dist_model=dist_model,
    )
    _COSMO_CACHE[key] = bundle
    return bundle


@timed
def cosmology_bundle_from_astropy(
    cosmo: FlatLambdaCDM,
    *,
    sigma_8: float | None = None,
    n_s: float | None = None,
) -> CosmologyBundle:
    """Build or fetch a cached ``CosmologyBundle`` from an ``astropy`` cosmology object.

    Evaluates all ``CLensPy`` tables in the fixed fiducial flat-LCDM cosmology
    represented by ``cosmo`` together with perturbation parameters ``sigma_8``
    and ``n_s``.
    """
    if not isinstance(cosmo, FlatLambdaCDM):
        raise TypeError(
            f"Expected astropy.cosmology.FlatLambdaCDM, got {type(cosmo).__name__}."
        )
    h0 = float(cosmo.H0.value)
    om0 = float(cosmo.Om0)
    ob0_raw = getattr(cosmo, "Ob0", None)
    if ob0_raw is not None and float(ob0_raw) > 0.005:
        ob0 = float(ob0_raw)
    else:
        ob0 = min(0.048, 0.20 * om0)
    sig8 = float(sigma_8) if sigma_8 is not None else float(getattr(cosmo, "sigma8", 0.81))
    ns = float(n_s) if n_s is not None else float(getattr(cosmo, "n_s", 0.96))

    cfg = CosmologyConfig(
        H0=h0,
        Omega_m0=om0,
        Omega_b0=ob0,
        sigma_8=sig8,
        n_s=ns,
    )
    return get_cosmology_bundle(cfg)


def halo_bias_spline_lambda_1h(
    bundle: CosmologyBundle,
    z_eff: float,
    *,
    M_pivot_hiMsun: float = 1.15e14,
) -> tuple[CubicSpline, float, float]:
    """Build a CubicSpline of relative halo bias b(lambda_1h)/b(20) vs ln(lambda_1h).

    Evaluated in ``bundle``'s fiducial cosmology via CLensPy's Tinker (2010)
    ``BiasModel``.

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
