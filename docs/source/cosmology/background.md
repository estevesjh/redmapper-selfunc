# Background Cosmology

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/cosmology/background.py`) · `Layer 1: Cosmology` · `~60.1 ms / call (Cannon)`

Provides the flat-$\Lambda$CDM comoving distances $\chi(z)$, linear and nonlinear matter power spectra $P(k, z)$, Tinker (2010) halo bias $b(M, z)$, 3D matter correlation $\xi_{\mathrm{mm}}(r, z)$ (`nonlinear` and `linear`), comoving $R_{200\mathrm{m}}(M)$, and linear projected correlation $w_{p,\mathrm{lin}}(R, z)$ consumed by all downstream survey, kernel, and richness-field modules.

> **Fiducial cosmology notice:** Fixed-cosmology calls to `get_cosmology_bundle` or `cosmology_bundle_from_astropy` evaluate `CLensPy` tables in a fixed **fiducial** flat-$\Lambda\mathrm{CDM}$ cosmology. Re-instantiate the bundle live when varying cosmological parameters inside an inference likelihood.

## Module

- Source: `src/redmapper_selfunc/cosmology/background.py`
- Key entry points: `get_cosmology_bundle`, `cosmology_bundle_from_astropy`, `CosmologyBundle.xi_mm_3d_hiMpc`, `CosmologyBundle.r200m_comoving_hiMpc`.
- External library: [`CLensPy`](https://github.com/estevesjh/clenspy) (`ComovingDistance`, `PkGrid`, `BiasModel`, `TwoHaloTerm`). Direct `camb` imports are banned across `src/`.

## Numerical framework

All `CLensPy` quantities are $h$-free ($\mathrm{Mpc}$, $M_\odot$, $\mathrm{Mpc}^3$). `CosmologyBundle` applies explicit $h = H_0 / 100$ conversions at the Layer 1 boundary:

$$\chi_h(z) = h\,\chi_{\mathrm{CLensPy}}(z), \qquad w_{p,\mathrm{lin}}(R_h, z) = h\,\Sigma_{\mathrm{2h,lin}}(R_h / h, z).$$

The relative halo-bias spline $b(\lambda_{\mathrm{1h}}) / b(20)$ is evaluated on 64 log-spaced knots $\lambda_{\mathrm{1h}} \in [1, 350]$ at pivot mass $M_{200\mathrm{m}}(\lambda_{\mathrm{1h}} = 20) = 1.15 \times 10^{14}\,h^{-1}\,M_\odot$.

## Configuration setup

```yaml
cosmology:
  H0: 70.0
  Omega_m0: 0.30
  Omega_b0: 0.048
  sigma_8: 0.81
  n_s: 0.96
```

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `H0` | Hubble constant at $z = 0$ | $\mathrm{km\,s^{-1}\,Mpc^{-1}}$ | 70.0 |
| `Omega_m0` | Total matter density parameter | — | 0.30 |
| `Omega_b0` | Baryon density parameter | — | 0.048 |
| `sigma_8` | Linear fluctuation amplitude in $8\,h^{-1}\,\mathrm{Mpc}$ spheres | — | 0.81 |
| `n_s` | Scalar spectral index | — | 0.96 |

## DataBlock inputs & outputs

| Entry | Meaning | Units / shape | Produced by / Consumed by |
| :--- | :--- | :--- | :--- |
| `cosmology.*` | Flat-$\Lambda$CDM parameters | scalars | YAML config / `get_cosmology_bundle` |
| `chi_hiMpc`, `wp_lin_hiMpc` | Comoving distance & linear $w_p$ | $h^{-1}\,\mathrm{Mpc}$ | `background.py` / `annular_density.py`, `radial_richness_profile.py` |
