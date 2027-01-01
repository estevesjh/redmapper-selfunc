# Blind 3D Host Recovery ($A_\lambda$)

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/host_recovery.py`) · `Layer 3: Selection` · `100% blind real-survey photometry`

Computes the blind 3D host-member richness recovery $A_\lambda \equiv \lambda_{\mathrm{1h}} / \lambda_{\mathrm{tr}}$ and conditional host-member exceedance probability $P(\lambda_{\mathrm{1h}} \ge \Delta \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{cut}})$ strictly from survey photometry, inner 1-halo clustering scales, color-stretch photometric-redshift quadrature, optical mis-centering, discrete Analytic $\Delta s$ neighbor-overlap losses, binomial plus coherent scatter, and blind sky-mask attenuation.

## Module

- Source: `src/redmapper_selfunc/selection/host_recovery.py`
- Re-exported from: `redmapper_selfunc.selection`
- Layer boundary: Layer 3 (`selection/`) — imports `survey/color_coordinate.py`, `selection/neighbor_overlap.py`, `selection/single_galaxy_jump_kernel.py`, and optional `cosmology/background.py`.
- Blind firewall: every Pydantic configuration enforces `extra="forbid"`, rejecting simulation halo masses and truth membership labels.

## Public API

| Symbol | Kind | Role |
| :--- | :--- | :--- |
| `SatelliteProfileConfig` | Pydantic `BaseModel` | Blind physical satellite scale radius $r_{s,\mathrm{sat}}(\lambda_{\mathrm{tr}}, z)$ (truncated NFW or Einasto) |
| `RedFractionConfig` | Pydantic `BaseModel` | Radial red-sequence fraction $f_{\mathrm{red}}(R, z)$ (parametric or measured radial profile) |
| `MiscenteringConfig` | Pydantic `BaseModel` | Swappable optical mis-centering prior (`external_gamma_prior`, `self_calibrated_core`, or `none`) |
| `SkyMaskAttenuationConfig` | Pydantic `BaseModel` | Blind lognormal mask attenuation ($\mu_{\ln m}, \sigma_{\ln m}$) and footprint retention $f_{\mathrm{ret}}$ |
| `HostRecoveryConfig` | Pydantic `BaseModel` | Master host-recovery schema combining profiles, photo-$z$, $\sigma_{\mathrm{coh}}$, and optional `NeighborOverlapResult` |
| `projected_satellite_profile` | Function | Line-of-sight projection of 3D-truncated NFW or Einasto satellite density |
| `satellite_scale_radius_from_halo_mass` | Function (`@timed`) | Optional fiducial-cosmology `CLensPy` helper mapping $M_{200\mathrm{m}}$ to $r_{s,\mathrm{sat}}$ |
| `evaluate_host_recovery_mean` | Function (`@timed`) | Blind 3D host recovery $A_\lambda^{\mathrm{3D}}(R_{\mathrm{off}}, \Delta z \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{cut}}) \in [0, 1.03]$ |
| `evaluate_host_richness_exceedance` | Function (`@timed`) | Marginalized conditional exceedance probability $P(\lambda_{\mathrm{1h}} \ge \Delta \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{cut}})$ |

## Mathematical formulation

### 1. Three-dimensional host recovery $A_\lambda^{\mathrm{3D}}$

At a fixed threshold aperture $R_{\mathrm{cut}} = (\lambda_{\mathrm{cut}} / 100)^{0.2}\,h^{-1}\,\mathrm{Mpc}$, the mean host-member richness fraction recovered for a cluster mis-centered by physical offset $R_{\mathrm{off}}$ and photometric-redshift error $\Delta z = z_\lambda - z$ integrates redMaPPer's matched filter over the satellite phase-space density $\Phi_{\mathrm{sat}}$:

$$
\begin{aligned}
A_\lambda^{\mathrm{3D}}(R_{\mathrm{off}}, \Delta z
  \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{cut}})
&= \int \mathrm{d}^2\mathbf{R}\,\mathrm{d}m_{\mathrm{gal}}
   \int \mathrm{d}\chi^2\;
   p_{\mathrm{mem}}\,\theta_r\,\theta_i\,\Phi_{\mathrm{sat}},
\end{aligned}
$$

where the projected distance from the mis-centered aperture center is

$$
R_{\mathrm{ap}}(r, \phi; R_{\mathrm{off}})
= \sqrt{r^2 + R_{\mathrm{off}}^2 - 2 r R_{\mathrm{off}}\cos\phi},
$$

and red-sequence galaxies experience a color-space offset $\Delta s = s(z + \Delta z) - s(z)$ along the Fisher redshift tangent vector from `survey/color_coordinate.py`:

$$
\chi_{\mathrm{red}}^2(\Delta s)
= (\epsilon_\parallel - \Delta s)^2 + \epsilon_\perp^2,
\qquad
\epsilon_\parallel \sim \mathcal{N}(0, 1),
\quad
\epsilon_\perp^2 \sim \chi^2_{N_{\mathrm{col}} - 1}.
$$

Blue-cloud cluster galaxies (fraction $1 - f_{\mathrm{red}}(r, z)$) receive an additional color distance offset $\Delta\chi_{\mathrm{blue}}^2$, reducing their acceptance inside $\chi^2 \le \chi_{\max}^2$. In the live redMaPPer `parfile` + `bkgfile` path, bright-magnitude sentinel cells carrying `+\infty` or `NaN` in `sigma_g_lookup` indicate zero background density ($b_{\mathrm{phys}} = 0 \Rightarrow p_{\mathrm{mem}} = 1$). Because soft faint-end luminosity acceptance above $m_{\max}(z)$ and outer-shell scatter can elevate recovered host richness slightly above unity, $A_\lambda^{\mathrm{3D}}$ is bounded by $[0, 1.03]$, matching Paper I's $A_{\max} = 1.03$ ceiling.

### 2. Blind satellite profile and optional `CLensPy` mapping

The physical satellite scale radius $r_{s,\mathrm{sat}}(\lambda_{\mathrm{tr}}, z)$ and 3D truncation radius $r_{\mathrm{trunc}}(\lambda_{\mathrm{tr}}, z)$ are calibrated blindly from the inner 1-halo core of $\xi_{c\lambda}(R)$:

$$
\begin{aligned}
r_{s,\mathrm{sat}}(\lambda_{\mathrm{tr}}, z)
&= r_{s,20}
   \left(\frac{\lambda_{\mathrm{tr}}}{\lambda_{\mathrm{piv}}}\right)^{\alpha_r}
   \left(\frac{1 + z}{1 + z_{\mathrm{piv}}}\right)^{\gamma_r}, \\
r_{\mathrm{trunc}}(\lambda_{\mathrm{tr}}, z)
&= r_{\mathrm{trunc,piv}}
   \left(\frac{\lambda_{\mathrm{tr}}}{\lambda_{\mathrm{piv}}}\right)^{\alpha_t}
   \left(\frac{1 + z}{1 + z_{\mathrm{piv}}}\right)^{\gamma_t},
\end{aligned}
$$

with default $\gamma_t = -1$ reflecting physical $R_{200\mathrm{m}}(M, z) \propto (1 + z)^{-1}$ scaling so a fixed physical $R_{\mathrm{cut}}$ encloses a larger fraction of the host halo at higher redshift. Both a 3D-truncated NFW density $[x(1+x)^2]^{-1}$ and a 3D-truncated Einasto profile $\exp[-(2/\alpha_E)(x^{\alpha_E} - 1)]$ inside $r_{\mathrm{trunc}}$ are supported. When comparing against halo-model expectations in a fiducial or trial flat $\Lambda\mathrm{CDM}$ cosmology, `satellite_scale_radius_from_halo_mass` evaluates $r_{s,\mathrm{sat}} = R_{200\mathrm{m,phys}}(M_{200\mathrm{m}}, z) / c_{\mathrm{sat}}$ via `CLensPy` (`CosmologyBundle` or `astropy.cosmology.FlatLambdaCDM`).

### 3. Conditional host-member exceedance probability

Marginalizing over photo-$z$ Gauss–Legendre nodes $(\Delta z_q, w_q)$, optical mis-centering offsets $(R_{\mathrm{off},m}, w_m)$, discrete Analytic $\Delta s$ neighbor-overlap log-losses $P_{\mathrm{ov}}(L \mid \lambda_{\mathrm{tr}}, z)$, and sky-mask Gauss–Hermite nodes $(m_s, w_s)$ defines the effective mean recovery $A_{\mathrm{eff}} = m_s\,e^{-L}\,A_\lambda^{\mathrm{3D}}(R_{\mathrm{off},m}, \Delta z_q)$ and conditional host dispersion:

$$
\begin{aligned}
\mu_{\mathrm{1h}}
&= \lambda_{\mathrm{tr}}\,A_{\mathrm{eff}}, \\
\sigma_{\mathrm{1h}}^2
&= \lambda_{\mathrm{tr}}\,A_{\mathrm{eff}}\,(1 - A_{\mathrm{eff}})
   + (\sigma_{\mathrm{coh}}\,\mu_{\mathrm{1h}})^2.
\end{aligned}
$$

Weighting the normal exceedance probability $\Phi[(\mu_{\mathrm{1h}} - \Delta)/\sigma_{\mathrm{1h}}]$ for $\Delta > 0$ (and unity for $\Delta \le 0$) by the joint quadrature weights and multiplying by the blind footprint retention $f_{\mathrm{ret}}$ and BCG percolation completeness $C_{\mathrm{perc\text{-}cen}}$ yields $P(\lambda_{\mathrm{1h}} \ge \Delta \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{cut}})$.

## Blind inputs and swappable options

| Sub-schema | Swappable modes | Blind survey input |
| :--- | :--- | :--- |
| `SatelliteProfileConfig` | `truncated_nfw`, `einasto` | Inner 1-halo $\xi_{c\lambda}(R)$ scale radius $r_{s,\mathrm{sat}}$ |
| `RedFractionConfig` | `parametric`, `measured_table` | Background-subtracted radial red-sequence fraction $f_{\mathrm{red}}(R, z)$ |
| `MiscenteringConfig` | `external_gamma_prior`, `self_calibrated_core`, `none` | X-ray/SZ $(f_{\mathrm{mis}}, \tau_{\mathrm{mis}})$ or inner $\xi_{c\lambda}(R)$ / `P_sat` |
| `SkyMaskAttenuationConfig` | `enabled=True` / `False` | Footprint mask $f_{\mathrm{mask}} < 0.20$ retention $f_{\mathrm{ret}}$ and $(\mu_{\ln m}, \sigma_{\ln m})$ |
| `HostRecoveryConfig.overlap_result` | `NeighborOverlapResult` or `None` | Analytic $\Delta s$ neighbor-overlap operator (`percolation`, `pass2`, `none`) |
