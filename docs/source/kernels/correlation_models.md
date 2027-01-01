# Spatial Correlation Models ($\xi_{\lambda\lambda}$ & $\xi_{c\lambda}$)

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/kernels/correlation_models.py`) · `Layer 2: Kernels` · `~1–3 ms / call`

Unified 3D spatial correlation backends, exact window-convolution operators, and blind calibration fitters shared by both the random-sightline richness auto-correlation $\xi_{\lambda\lambda}(R, \pi)$ and the cluster–richness cross-correlation $\xi_{c\lambda}(R, \pi)$. Supports both a cosmology-dependent `CLensPy` halo-model backend and two cosmology-free empirical 3D kernels (`ExpPL` and `TwoComp`) with zero cosmological circularity.

## Nomenclature unification

This module implements the package-wide nomenclature unification retiring legacy annular-density names $n_\lambda(R, z)$ and $\Sigma_\lambda(R)$ in favor of the dimensionless two-point richness correlations $\xi_{c\lambda}(R, \pi)$ and $\xi_{\lambda\lambda}(R, \pi)$:

$$
\begin{aligned}
\xi_{c\lambda}(R, \pi)
&\equiv \frac{\langle \lambda(R, \pi) \rangle}
             {\lambda_{\mathrm{rnd}}(z)} - 1, \\
\xi_{\lambda\lambda}(R, \pi)
&\equiv \frac{\langle \lambda_{\mathrm{rnd}}(0),\,
                     \lambda_{\mathrm{rnd}}(R, \pi) \rangle}
            {\lambda_{\mathrm{rnd}}^2(z)}.
\end{aligned}
$$

Here $\langle \lambda(R, \pi) \rangle$ denotes the stacked cluster richness field at transverse comoving separation $R$ and line-of-sight separation $\pi$ (both in $h^{-1}\,\mathrm{Mpc}$), and $\lambda_{\mathrm{rnd}}(z)$ is the uncorrelated random-sightline richness.

## Unified line-of-sight window $w_z(\pi)$ and exact $[w_z \ast w_z](\pi)$

`LineOfSightWindowConfig` parameterizes the normalized **single-sightline** line-of-sight window $w_z(\pi)$ entering $\xi_{c\lambda}(R, \pi)$ and constructs the pair window $[w_z \ast w_z](\pi)$ entering $\xi_{\lambda\lambda}(R, \pi)$ via exact analytic self-convolution:

- **Single Gaussian (`gaussian`):**

$$
\begin{aligned}
w_z(\pi)
&= \mathcal{N}\!\left(\pi;\, 0, \sigma_{\pi,\mathrm{1w}}^2\right), \\
[w_z \ast w_z](\pi)
&= \mathcal{N}\!\left(\pi;\, 0, 2\,\sigma_{\pi,\mathrm{1w}}^2\right).
\end{aligned}
$$

- **Two-Gaussian core plus wings (`two_gaussian`):**

$$
\begin{aligned}
w_z(\pi)
&= (1 - f_{\mathrm{wing}})\,
   \mathcal{N}\!\left(\pi;\, 0, \sigma_{\mathrm{core,1w}}^2\right) \\
&\quad + f_{\mathrm{wing}}\,
   \mathcal{N}\!\left(\pi;\, 0, \sigma_{\mathrm{wing,1w}}^2\right),
\end{aligned}
$$

whose exact analytic self-convolution is the 3-Gaussian mixture

$$
\begin{aligned}
[w_z \ast w_z](\pi)
&= (1 - f_{\mathrm{wing}})^2\,
   \mathcal{N}\!\left(\pi;\, 0, 2\,\sigma_{\mathrm{core,1w}}^2\right) \\
&\quad + 2\,f_{\mathrm{wing}}(1 - f_{\mathrm{wing}})\,
   \mathcal{N}\!\left(\pi;\, 0,
     \sigma_{\mathrm{core,1w}}^2 + \sigma_{\mathrm{wing,1w}}^2\right) \\
&\quad + f_{\mathrm{wing}}^2\,
   \mathcal{N}\!\left(\pi;\, 0, 2\,\sigma_{\mathrm{wing,1w}}^2\right).
\end{aligned}
$$

This guarantees exact self-consistency between single-sightline and pair-sightline projections: $\int [w_z \ast w_z](\pi)\,\mathrm{d}\pi = 1$ and $\mathrm{Var}(w_z \ast w_z) = 2\,\mathrm{Var}(w_z)$ identically.

## Swappable 3D correlation backends

All backends are validated through the strict Pydantic discriminated union `SpatialCorrelationModelConfig` (`extra="forbid"`, rejecting mock or truth keys).

### Option A: Cosmology-dependent halo model (`cosmology_dependent`)

> **Fiducial cosmology notice:** Fixed-cosmology calls to `CosmologyDependentCorrelationConfig` evaluate `CLensPy` power spectra, distances, and Tinker (2010) halo bias in a **fiducial** flat-$\Lambda\mathrm{CDM}$ cosmology (either `CosmologyConfig` or a user-supplied `astropy.cosmology.FlatLambdaCDM` object). When sampling cosmological parameters, instantiate the configuration or `CosmologyBundle` live at each trial cosmology. Every returned result carries `cosmology_note` flagging this explicitly.

Using one shared richness-weighted bias $\bar{b}_\lambda(z)$ (`MeasuredRichnessBiasConfig` or `PowerLawRichnessBiasConfig`), `CLensPy` evaluates either the **nonlinear** (Halofit) or **linear** matter correlation $\xi_{\mathrm{mm}}(r, z)$ and Tinker (2010) host halo bias $b(M_{200\mathrm{m}}, z)$:

$$
\begin{aligned}
\xi_{\lambda\lambda}^{\mathrm{lss}}(R, \pi)
&= \bar{b}_\lambda^2(z)\,
   \xi_{\mathrm{mm}}^{WW,\mathrm{ex}}(R, \pi), \\
\xi_{c\lambda}^{\mathrm{2h}}(R, \pi \mid M, z)
&= b(M, z)\,\bar{b}_\lambda(z)\,
   \xi_{\mathrm{mm}}^{W,\mathrm{ex}}(R, \pi \mid M, z).
\end{aligned}
$$

By default, $\xi_{\lambda\lambda}^{\mathrm{lss}}$ applies physical two-halo exclusion below $R_{\mathrm{excl}} = 2\,R_{200\mathrm{m}}(M_{\mathrm{excl}})$ ($M_{\mathrm{excl}} = 10^{13}\,h^{-1}\,M_\odot$), while $\xi_{c\lambda}^{\mathrm{2h}}$ excludes the host halo sphere $R_{\mathrm{excl}} = R_{200\mathrm{m}}(M_{200\mathrm{m}})$. The parametric bias option follows

$$
\bar{b}_\lambda(z)
= b_{\mathrm{piv}}\,
  \left(\frac{1 + z}{1 + z_{\mathrm{piv}}}\right)^{\gamma_z}.
$$

### Option B: Cosmology-free empirical 3D kernels (`ExpPL` & `TwoComp`)

Both empirical backends make **zero** calls to `CLensPy`, removing the halo mass function, Tinker (2010) bias, and $P_{\mathrm{mm}}(k, z)$ completely (exact zero drift under cosmology changes):

- **`ExpPL` (`cosmology_free_exppl`):** exponentially cut power law ($r_0 = 10\,h^{-1}\,\mathrm{Mpc}$, $r_{\mathrm{cut}} = 60\,h^{-1}\,\mathrm{Mpc}$, $0 < \gamma < 3$):

$$
\xi_{\mathrm{lss}}(r)
= A\,\left(\frac{r}{r_0}\right)^{-\gamma}
  \exp\!\left(-\frac{r}{r_{\mathrm{cut}}}\right).
$$

- **`TwoComp` (`cosmology_free_twocomp`):** Plummer 1-halo core plus `ExpPL` 2-halo tail:

$$
\begin{aligned}
\xi_{\mathrm{lss}}(r)
&= A_{\mathrm{2h}}\,\Bigg\{
     \frac{A_{\mathrm{1h}}}{A_{\mathrm{2h}}}
     \left[1 + \left(\frac{r}{r_{\mathrm{1h}}}\right)^2\right]^{-3/2} \\
&\qquad
     + \left(\frac{r}{r_0}\right)^{-\gamma}
       \exp\!\left(-\frac{r}{r_{\mathrm{cut}}}\right)
   \Bigg\}.
\end{aligned}
$$

The Plummer 1-halo core captures intra-halo pairs at sub-Mpc separations (`component="total"`), while the isolated 2-halo `ExpPL` tail (`component="two_halo"`) supplies $\xi_{\lambda\lambda}^{\mathrm{lss}}(0, 0)$ and $\xi_{c\lambda}^{\mathrm{2h}}(R, \pi)$.

## Mean sightline richness $\mu_{\mathrm{2h}}$ and outer-ring transfer

In cosmology-dependent mode, the mean correlated sightline richness at fixed threshold aperture $R_{\mathrm{cut}} = R_\lambda(\lambda_{\mathrm{cut}})$ is

$$
\begin{aligned}
\mu_{\mathrm{2h}}(M, z;\, \lambda_{\mathrm{cut}})
&= \lambda_{\mathrm{rnd}}(z;\, \lambda_{\mathrm{cut}}) \\
&\quad \times \Bigl[
     1 + b(M, z)\,\bar{b}_\lambda(z)\,
     \xi_{\mathrm{mm}}^{W,\mathrm{ex}}(0, 0 \mid M, z)
   \Bigr].
\end{aligned}
$$

In cosmology-free mode, `predict_mean_sightline_richness` evaluates $\mu_{\mathrm{2h}} = \lambda_{\mathrm{rnd}}\,[1 + \xi_{c\lambda}^{\mathrm{2h}}(0, 0)]$ directly or transfers a measured member-free outer cluster ring ($R_{\mathrm{ring}} \in [2, 3]\,R_\lambda$) inward using the amplitude-invariant geometric ratio:

$$
\begin{aligned}
\delta_{\lambda,\mathrm{2h}}(0)
&= \frac{\xi_{\mathrm{lss}}^{W,\mathrm{ex}}(0;\, R_{\mathrm{ex}})}
     {\xi_{\mathrm{lss}}^{W,\mathrm{ex}}(R_{\mathrm{ring}};\,
        R_{\mathrm{ex}})}
   \Bigl[
     \xi_{c\lambda}^{\mathrm{obs}}(R_{\mathrm{ring}})
     + I_{\mathrm{ex}}(R_{\mathrm{ring}};\, R_{\mathrm{ex}})
   \Bigr] \\
&\quad - I_{\mathrm{ex}}(0;\, R_{\mathrm{ex}}),
\end{aligned}
$$

where $I_{\mathrm{ex}}(R;\, R_{\mathrm{ex}}) = [W_\lambda \ast w_z \ast \Theta(R_{\mathrm{ex}} - r)](R, 0)$ is the window-averaged excluded-sphere fraction.

## Strictly blind calibration fitters

Two zero-cosmology fitters calibrate the empirical 3D correlation shape and inner satellite concentration directly from survey stacks without halo masses or `CLensPy`:

1. **`fit_exppl_from_xi_lambda_lambda`:** fits `(amplitude, gamma)` of `ExpPLCorrelationConfig` to displaced-aperture random-sky $\xi_{\lambda\lambda}(R, 0)$, automatically enforcing the strictly disjoint pair cut $R > 2\,R_{\mathrm{ap}}$ (zero shared galaxies).
2. **`fit_satellite_scale_radius_from_inner_xi_cl`:** fits the physical satellite NFW scale radius $r_{s,\mathrm{phys}}$ and 1-halo amplitude $A_{\mathrm{1h}}$ to the inner core ($0 < R \le R_\lambda$) of stacked $\xi_{c\lambda}(R)$ using the exact 3D-truncated projected NFW profile ($x = R_{\mathrm{phys}} / r_{s,\mathrm{phys}}$, $\tau = r_{\mathrm{trunc,phys}} / r_{s,\mathrm{phys}}$, $R_{\mathrm{phys}} = R / (1 + z_{\mathrm{eff}})$):

$$
\xi_{c\lambda}^{\mathrm{1h}}(R)
= A_{\mathrm{1h}}\,
  f_{\mathrm{trunc}}\!\left(
    \frac{R_{\mathrm{phys}}}{r_{s,\mathrm{phys}}};\,
    \frac{r_{\mathrm{trunc,phys}}}{r_{s,\mathrm{phys}}}
  \right),
$$

with $f_{\mathrm{trunc}}(x;\, \tau) = 0$ for $x \ge \tau$ and smooth $x = 1$ limit $\sqrt{\tau^2 - 1}\,(\tau + 2) / [3(\tau + 1)^2]$.

## Configuration options

| Class / Field | Meaning | Units | Default |
| :--- | :--- | :--- | :--- |
| `LineOfSightWindowConfig.window_type` | `gaussian` or `two_gaussian` single-sightline $w_z(\pi)$ | — | `gaussian` |
| `LineOfSightWindowConfig.sigma_pi_1w_hiMpc` | Single-sightline Gaussian width $\sigma_{\pi,\mathrm{1w}}$ | $h^{-1}\,\mathrm{Mpc}$ | `60.0` |
| `LineOfSightWindowConfig.sigma_core_1w_hiMpc`, `sigma_wing_1w_hiMpc`, `f_wing` | Two-Gaussian single-sightline core, wing, and wing fraction | $h^{-1}\,\mathrm{Mpc}$, — | `None`, `None`, `0.0` |
| `MeasuredRichnessBiasConfig.b_bar_lambda` | Measured constant $\bar{b}_\lambda$ | — | required |
| `PowerLawRichnessBiasConfig.b_piv`, `gamma_z`, `z_piv` | Parametric $\bar{b}_\lambda(z)$ curve | — | required, `0.0`, `0.45` |
| `CosmologyDependentCorrelationConfig.power_spectrum` | `nonlinear` or `linear` $P(k)$ | — | `nonlinear` |
| `CosmologyDependentCorrelationConfig.exclusion_mass_hiMsun` | Two-halo exclusion mass $M_{\mathrm{excl}}$ | $h^{-1}\,M_\odot$ | $10^{13}$ |
| `ExpPLCorrelationConfig.r_0_hiMpc`, `r_cut_hiMpc` | `ExpPL` pivot and cutoff scales | $h^{-1}\,\mathrm{Mpc}$ | `10.0`, `60.0` |
| `TwoCompEmpiricalCorrelationConfig.r_1h_hiMpc` | Plummer 1-halo core radius $r_{\mathrm{1h}}$ | $h^{-1}\,\mathrm{Mpc}$ | `0.5` |

## Public API

| Symbol | Kind | Summary |
| :--- | :--- | :--- |
| `LineOfSightWindowConfig` | Pydantic model | Single-sightline $w_z(\pi)$ config (`gaussian` or `two_gaussian`) with exact self-convolution to $[w_z \ast w_z](\pi)$. |
| `MeasuredRichnessBiasConfig`, `PowerLawRichnessBiasConfig`, `RichnessBiasConfig` | Pydantic union | Shared richness-weighted bias $\bar{b}_\lambda(z)$ schema (`source="measured"` or `"power_law"`). |
| `CosmologyDependentCorrelationConfig` | Pydantic model | `CLensPy` nonlinear/linear halo-model backend accepting `CosmologyConfig` or Astropy `FlatLambdaCDM`. |
| `ExpPLCorrelationConfig`, `TwoCompEmpiricalCorrelationConfig`, `SpatialCorrelationModelConfig` | Pydantic union | Cosmology-free empirical 3D kernels (`ExpPL`, Plummer + `ExpPL`) and swappable discriminated union. |
| `evaluate_los_single_window`, `evaluate_los_pair_window` | Functions | Evaluate $w_z(\pi)$ and exact self-convolved $[w_z \ast w_z](\pi)$ in $h\,\mathrm{Mpc}^{-1}$. |
| `evaluate_xi_3d_hiMpc`, `evaluate_excluded_sphere_fraction` | Functions | Evaluate 3D $\xi(r)$ components (`two_halo`, `one_halo`, `total`) and window-averaged $I_{\mathrm{ex}}(R, \pi;\, R_{\mathrm{excl}})$. |
| `evaluate_xi_lambda_lambda_lss` | Function (`@timed`) | Double-window $[W_\lambda \ast W_\lambda \ast (w_z \ast w_z) \ast \xi](R, \pi)$ for $\xi_{\lambda\lambda}^{\mathrm{lss}}$. |
| `evaluate_xi_cluster_lambda_2h` | Function (`@timed`) | Single-window halo-excluded $[W_\lambda \ast w_z \ast \xi_{\mathrm{ex}}](R, \pi)$ for $\xi_{c\lambda}^{\mathrm{2h}}$. |
| `predict_mean_sightline_richness` | Function (`@timed`) | Predict $\mu_{\mathrm{2h}}$ via halo model, direct empirical model, or $[2, 3]\,R_\lambda$ outer-ring inward transfer. |
| `fit_shared_richness_bias_from_correlations` | Function (`@timed`) | Fit the single shared $\bar{b}_\lambda(z)$ jointly to $(\xi_{\lambda\lambda}, \xi_{c\lambda})$ or either observable alone. |
| `fit_exppl_from_xi_lambda_lambda` | Function (`@timed`) | Blindly fit cosmology-free `ExpPL` `(amplitude, gamma)` to disjoint-aperture ($R > 2\,R_{\mathrm{ap}}$) $\xi_{\lambda\lambda}(R, 0)$. |
| `truncated_nfw_projected_profile`, `fit_satellite_scale_radius_from_inner_xi_cl` | Functions | Exact 3D-truncated projected NFW profile and blind inner-core $(r_{s,\mathrm{phys}}, A_{\mathrm{1h}}, \chi^2_{\mathrm{red}})$ fitter. |
