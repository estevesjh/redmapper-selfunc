# Fisher Color-Stretch Coordinate & Photo-$z$ Kernel

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/survey/color_coordinate.py`) · `Layer 2: Survey` · `< 20 ms/build`

Constructs the strictly blind Fisher red-sequence color-stretch coordinate $s(z)$ directly from survey red-sequence calibration files and exposes the Student-$t$ photometric-redshift kernel that feeds 3D host recovery $A_\lambda^{\mathrm{3D}}$, analytic redshift-bin selection $S_j(z \mid \lambda_{\mathrm{tr}})$, and neighbor color-overlap bounds $\Delta s$.

## Module

- Source: `src/redmapper_selfunc/survey/color_coordinate.py`

## Mathematical framework

### Standalone Fisher color-stretch coordinate

Given the blind redMaPPer red-sequence model---pivot colors $\mathbf{c}_0(z)$, color-magnitude slopes $\mathbf{s}_{\mathrm{RS}}(z)$, pivot magnitude $m_{\mathrm{piv}}(z)$, intrinsic covariance $\mathbf{C}_{\mathrm{RS}}(z)$, characteristic apparent magnitude $m_\star(z)$, and survey band magnitude-error curves $\sigma_b(m)$---the mean color at fixed galaxy magnitude $m$ is

$$
\bar{\mathbf{c}}(z; m)
= \mathbf{c}_0(z)
  + \mathbf{s}_{\mathrm{RS}}(z)\,\bigl[m - m_{\mathrm{piv}}(z)\bigr].
$$

Evaluating the redshift tangent vector $\mathbf{t}(z)$ and total color covariance $\mathbf{C}_{\mathrm{col}}(z)$ at $m_{\mathrm{eval}}(z) = m_\star(z) + 1$ yields the local Fisher color-redshift uncertainty $\sigma_c(z)$:

$$
\begin{aligned}
\mathbf{t}(z)
&= \left.
     \frac{\partial \bar{\mathbf{c}}(z; m)}{\partial z}
   \right|_{m = m_\star(z) + 1}, \\
\mathbf{C}_{\mathrm{col}}(z)
&= \mathbf{C}_{\mathrm{RS}}(z)
   + \mathbf{C}_{\mathrm{phot}}\bigl(m_{\mathrm{eval}}, z\bigr)
   + \sigma_{m_{\mathrm{ref}}}^2\,
     \mathbf{s}_{\mathrm{RS}}(z)\,\mathbf{s}_{\mathrm{RS}}(z)^T,
\end{aligned}
$$

$$
\sigma_c^{-2}(z)
= \mathbf{t}(z)^T \mathbf{C}_{\mathrm{col}}^{-1}(z)\,\mathbf{t}(z),
\qquad
s(z)
= \int_{z_0}^{z} \frac{\mathrm{d}z'}{\sigma_c(z')}.
$$

The integral is accumulated over every redshift sub-interval with 4-point Gauss--Legendre quadrature, and inversion $z(s) = s^{-1}(s)$ uses monotonic PCHIP interpolation polished by Newton iteration so $z(s(z)) = z$ holds to better than $10^{-10}$.

### Color-stretch Student-$t$ photo-$z$ kernel

In color-stretch units $\Delta s_\lambda = s(z_\lambda) - s(z)$, the photometric-redshift residual follows a richness-scaled Student-$t$ distribution:

$$
u_s
= \frac{\Delta s_\lambda - \mu_s}{\sigma_s(\lambda_{\mathrm{tr}})}
\sim \mathrm{Student}\text{-}t(\nu_t),
\qquad
\sigma_s(\lambda_{\mathrm{tr}})
= \sigma_{s,20}
  \left(\frac{\lambda_{\mathrm{tr}}}{20}\right)^{\gamma_s}.
$$

This single kernel supplies two downstream operators:

1. **Gauss--Legendre quadrature nodes for $A_\lambda^{\mathrm{3D}}$:** each standardized node $u_q \in [-u_{\max}, +u_{\max}]$ maps back via $\Delta z_q = s^{-1}(s(z) + \mu_s + \sigma_s(\lambda_{\mathrm{tr}})\,u_q) - z$ with normalized Student-$t$ weights $\sum_q w_q = 1$.
2. **Analytic redshift-bin selection $S_j(z \mid \lambda_{\mathrm{tr}})$:** exact Student-$t$ CDF difference across bin edges $[z_j^{\min}, z_j^{\max}]$,

$$
\begin{aligned}
S_j(z \mid \lambda_{\mathrm{tr}})
&= F_{t,\nu_t}\!\left(
     \frac{s(z_j^{\max}) - s(z) - \mu_s}{\sigma_s(\lambda_{\mathrm{tr}})}
   \right) \\
&\quad - F_{t,\nu_t}\!\left(
     \frac{s(z_j^{\min}) - s(z) - \mu_s}{\sigma_s(\lambda_{\mathrm{tr}})}
   \right),
\end{aligned}
$$

which satisfies the exact partition of unity $\sum_j S_j(z \mid \lambda_{\mathrm{tr}}) = 1$ across contiguous bins.

## Blind inputs

| Input | Role | Source |
| :--- | :--- | :--- |
| `parfile` (`C0*`, `SLOPE0*`, `PIVOTMAG`, `SIGMA`) | Red-sequence locus and intrinsic covariance $\mathbf{C}_{\mathrm{RS}}(z)$ | Blind redMaPPer survey calibration |
| `mstar` (`Z`, `MSTAR`) | Characteristic apparent magnitude $m_\star(z)$ | Blind survey luminosity model |
| Band magnitude-error curves $\sigma_b(m)$ | Tridiagonal $\mathbf{C}_{\mathrm{phot}}$ and reference-band error $\sigma_{m_{\mathrm{ref}}}$ | Survey photometric error catalog |
| Spectroscopic BCG pairs (`z_spec`, `z_lam`, `lambda_obs`) | Maximum-likelihood calibration of $(\mu_s, \sigma_{s,20}, \gamma_s, \nu_t)$ | Blind spectroscopic overlap sample |

## API reference

### Classes

| Symbol | Role | Key attributes / methods |
| :--- | :--- | :--- |
| `ColorStretchConfig` | Strict Pydantic grid and quadrature settings (`extra="forbid"`) | `z_min`, `z_max`, `z_ref`, `n_grid`, `mstar_offset`, `dz_diff`, `gl_order` |
| `ColorStretchCoordinate` | Monotonic Fisher color-stretch coordinate $s(z)$ | `from_redmapper_parfile(...)`, `from_model_callables(...)`, `from_arrays(...)`, `from_table(...)`, `s_of_z(z)`, `z_of_s(s)`, `sigma_c_of_z(z)`, `delta_s(z_a, z_b)` |
| `PhotoZColorStretchConfig` | Strict Pydantic Student-$t$ photo-$z$ kernel parameters (`extra="forbid"`) | `mu_s`, `sigma_s_20`, `gamma_s`, `nu_t`, `lambda_pivot`, `n_quad`, `u_max` |
| `PhotoZColorStretchKernel` | Photo-$z$ distribution and selection operator | `sigma_s(lambda_tr)`, `pdf_delta_s(delta_s, lambda_tr)`, `pdf_z_lambda(z_lam, z_true, lambda_tr)`, `quadrature_nodes(lambda_tr, z)`, `redshift_bin_selection(...)` |

### Functions

| Function | Signature summary | Returns |
| :--- | :--- | :--- |
| `make_band_error_interpolator` | `(err_mag_grid, err_table)` | Vectorized `band_err_fn(band_mags)` callable |
| `fit_photoz_kernel_from_specz` | `(z_spec, z_lam, lambda_obs, color_coord, ...)` | Calibrated `PhotoZColorStretchConfig` |
| `photoz_quadrature_nodes` | `(lambda_tr, z, color_coord, cfg)` | Tuple `(dz_nodes, weights)` with $\sum_q w_q = 1$ |
| `redshift_bin_selection_probability` | `(z_true, lambda_tr, z_min, z_max, color_coord, cfg)` | Exact analytic $S_j(z \mid \lambda_{\mathrm{tr}}) \in [0, 1]$ |
