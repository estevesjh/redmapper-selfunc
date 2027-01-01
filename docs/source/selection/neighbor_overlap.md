# Analytic $\Delta s$ Neighbor Overlap Operator

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/neighbor_overlap.py`) · `Layer 3: Selection` · `~0.05 s/slice`

Computes the blind, zero-parameter neighbor overlap attenuation on both host members ($\lambda_{\mathrm{1h}}$) and line-of-sight interlopers ($\lambda_{\mathrm{2h}}$) by factorizing each neighboring cluster encounter into redshift-invariant color-stretch overlap $g_{\mathrm{col}}(\Delta s)$ times an analytic transverse cross-section (projected NFW-in-disc for $\lambda_{\mathrm{1h}}$; two-disc area overlap for $\lambda_{\mathrm{2h}}$), compounded over $k = 0, 1, 2, \dots$ neighbors via 1D FFT.

## Module

- Source: `src/redmapper_selfunc/selection/neighbor_overlap.py`

## Mathematical framework

### Blind encounter rate in color-stretch volume

Using the standalone Fisher coordinate $s(z)$ from `survey/color_coordinate.py`, the comoving line-of-sight element is $\mathrm{d}\chi = (\mathrm{d}\chi/\mathrm{d}z)\,\sigma_c(z)\,\mathrm{d}|\Delta s|$. The differential encounter rate of candidate neighbors with logarithmic comoving abundance $\phi_{\mathrm{ob}}(\ln\lambda_b, z) \equiv \mathrm{d}n_{\mathrm{ob}} / \mathrm{d}\ln\lambda_b$ in $(h^{-1}\,\mathrm{Mpc})^{-3}$ at physical transverse separation $R_b$ (comoving area $2\pi (1 + z)^2 R_b\,\mathrm{d}R_b$) and symmetric color-stretch offset $\pm|\Delta s|$ is

$$
\begin{aligned}
\mathrm{d}\mathcal{R}
&= 2\,\phi_{\mathrm{ob}}(\ln\lambda_b, z)\,\mathrm{d}\ln\lambda_b\,
   2\pi (1 + z)^2 R_b\,\mathrm{d}R_b \\
&\quad \times
   \frac{\mathrm{d}\chi}{\mathrm{d}z}\,
   \sigma_c(z)\,\mathrm{d}|\Delta s| \\
&\quad \times
   \bigl[1 + \xi_{cc}(r \mid \lambda_h, \lambda_b, z)\bigr]\,
   \mathbf{1}(r_{\mathrm{3D}} \ge r_{\mathrm{excl}}),
\end{aligned}
$$

where the leading factor of $2$ accounts for both $\pm|\Delta s|$ sides along the line of sight. The encounter clustering backend is either the empirical exponentially cut power law (`cosmology_free_exppl`) or `CLensPy`'s nonlinear matter correlation and abundance-matched Tinker bias (`cosmology_dependent`). In `clustering_mode="cosmology_free_exppl"`, the operator avoids $P(k)$, $S_8$, the halo mass function, and halo bias completely; omitting `dchi_dz_hiMpc` uses a fixed flat $\Omega_{m,0} = 0.30$ geometric distance conversion for $\mathrm{d}\chi/\mathrm{d}z$, and supplying `dchi_dz_hiMpc` explicitly removes even that fixed geometric distance default.

### Redshift-invariant shared color overlap

Decomposing a galaxy's color residual parallel and perpendicular to the redshift tangent vector gives $\chi_h^2 = \epsilon_\parallel^2 + \epsilon_\perp^2$ in the host filter and $\chi_b^2 = (\epsilon_\parallel - \Delta s)^2 + \epsilon_\perp^2$ in the neighbor filter. Averaging over $\chi_h^2 \le \chi_{\max}^2$ yields a redshift-invariant color attenuation $g_{\mathrm{col}}(\Delta s; \lambda_h, \lambda_b)$:

- **Percolation masking (`mode="percolation"`):** multiplicative removal by the neighbor's membership weight $p_{\mathrm{mem}, b}$,

$$
g_{\mathrm{col}}^{\mathrm{perc}}(\Delta s)
= \left\langle
    \frac{\lambda_b u_b \rho_c(\chi_b^2)}
         {\lambda_b u_b \rho_c(\chi_b^2) + b_{\mathrm{eff}}(\chi_h^2)}
  \right\rangle_{\chi_h^2 \le \chi_{\max}^2}.
$$

- **Competing-template Pass-2 (`mode="pass2"`):** fractional drop in host membership weight relative to an isolated host,

$$
g_{\mathrm{col}}^{\mathrm{pass2}}(\Delta s)
= \frac{p_{\mathrm{iso}} - p_{\mathrm{deb}}(\Delta s)}{p_{\mathrm{iso}}},
\qquad
p_{\mathrm{deb}}
= \left\langle
    \frac{\lambda_h u_h \rho_c(\chi_h^2)}
         {\lambda_h u_h \rho_c(\chi_h^2)
          + \lambda_b u_b \rho_c(\chi_b^2)
          + b_{\mathrm{eff}}(\chi_h^2)}
  \right\rangle.
$$

### Analytic transverse cross-sections & 1D FFT compounding

- **Host members ($\lambda_{\mathrm{1h}}$):** projected 3D-truncated NFW satellite profile plus central BCG fraction integrated against the exact circle-arc overlap inside the neighbor disc of radius $R_{\lambda,b}$, yielding $f_{\mathrm{ov}}^{\mathrm{NFW}}(R_b \mid r_{s,\mathrm{sat}}, r_{\mathrm{trunc}}, R_{\lambda,b})$.
- **Sightline interlopers ($\lambda_{\mathrm{2h}}$):** exact closed-form two-disc area fraction $p_{\mathrm{2discs}}(R_b; R_{\lambda,h}, R_{\lambda,b}) = A_{\mathrm{lens}}(R_b; R_{\lambda,h}, R_{\lambda,b}) / (\pi R_{\lambda,h}^2)$, acting equally on projected single-galaxy halos and galaxy groups.

Single-encounter fractional losses $d = f_{\mathrm{tr}}(R_b)\,g_{\mathrm{col}}(\Delta s)$ convert to log-losses $L = -\ln(1 - d)$ and compound over $k = 0, 1, 2, \dots$ Poisson neighbors via 1D FFT to obtain the 1-halo log-loss mixture $P_{\mathrm{ov}}(L \mid \lambda_h, z)$ and the 2-halo cross-retention factor $Q_{\mathrm{2h}} = \langle e^{-L_{\mathrm{2h}}} \rangle$.

## Physical comparison of finder modes

| Mode | Neighbors acting on host | $\lambda_{\mathrm{1h}}$ mechanism | $\lambda_{\mathrm{2h}}$ mechanism | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| `percolation` | Richer only ($\lambda_b > \lambda_h$) | Multiplicative $(1 - p_{\mathrm{mem},b})$ masking + BCG completeness $C_{\mathrm{perc\text{-}cen}}$ | Poorer galaxy groups ($w \le \lambda_h$) untempered; richer-neighbor two-disc retention $Q_{\mathrm{2h}}$ | Real DES / LSST redMaPPer catalogs |
| `pass2` | All candidates ($\lambda_b \ge \lambda_{\min}$) | Symmetric competing-template loss + 1D $R_\lambda$ shrinkage feedback | Companion self-deblending $r_{\mathrm{self}}(\lambda_h, \lambda_b)$ + symmetric two-disc retention $Q_{\mathrm{2h}}$ | Unpercolated Pass-2 diagnostic runs |
| `none` | None | Exact delta at $L = 0$ ($P_{\mathrm{ov}}(0) = 1$) | Exact unity retention ($Q_{\mathrm{2h}} = 1$) | Isolated baseline sensitivity test |

For rich hosts ($\lambda_h \gtrsim 30$), `percolation` produces strictly smaller mean 1-halo loss than `pass2` because only rarer, richer neighbors ($\lambda_b > \lambda_h$) can mask the host's members.

### Scope boundary

In `percolation` mode, this operator retains poorer companions ($w \le \lambda_h$) untempered while truncating outranked companions above $\lambda_h$ (enforcing $w \le \lambda_h$ via `w_max_grp` in `CoxLevyLogNormalKernelConfig`), and applies richer-neighbor two-disc cross-retention $Q_{\mathrm{2h}}$ to $\lambda_{\mathrm{2h}}$ alongside multiplicative $(1 - p_{\mathrm{mem},b})$ masking and BCG completeness $C_{\mathrm{perc\text{-}cen}}$ on $\lambda_{\mathrm{1h}}$. Optical mis-centering onto projected interlopers contributes an additional $\lambda_{\mathrm{2h}}$ variance term that is modeled separately downstream rather than absorbed into the centered neighbor-overlap operator.

## Blind inputs

- Observed candidate logarithmic comoving abundance $\phi_{\mathrm{ob}}(\ln\lambda_b, z) \equiv \mathrm{d}n_{\mathrm{ob}}/\mathrm{d}\ln\lambda_b$ in $(h^{-1}\,\mathrm{Mpc})^{-3}$.
- Standalone `ColorStretchCoordinate` providing $\sigma_c(z)$.
- Effective luminosity-normalized redMaPPer background $b_{\mathrm{eff}}(\chi^2) = b(m_{\mathrm{eff}}, \chi^2, z) / \phi_{\mathrm{RM}}(m_{\mathrm{eff}}, z)$.
- Either blind `ExpPLClusteringParams` (`cosmology_free_exppl`, with optional explicit `dchi_dz_hiMpc` to bypass the fixed flat $\Omega_{m,0} = 0.30$ geometric default) or a `CosmologyBundle` wrapping `CLensPy` (`cosmology_dependent`).

## API reference

### Classes

| Symbol | Role | Key attributes |
| :--- | :--- | :--- |
| `NeighborOverlapConfig` | Strict Pydantic overlap operator settings (`extra="forbid"`) | `mode`, `clustering_mode`, `lambda_min_neighbor`, `r_excl_factor`, `n_fft`, `dL`, `max_delta_s` |
| `ExpPLClusteringParams` | Strict Pydantic cosmology-free `ExpPL` parameters (`extra="forbid"`) | `amplitude`, `gamma`, `r_piv_hiMpc`, `r_cut_hiMpc`, `bias_lambda_pivot`, `bias_norm_at_pivot`, `bias_slope` |
| `NeighborOverlapResult` | Output container at one redshift (`extra="forbid"`) | `L_grid`, `pmf_1h`, `pmf_2h_cross`, `Q_2h_mean`, `mean_loss_1h`, `expected_neighbors_1h`, `expected_neighbors_2h`, `bcg_mask_completeness`, `r_self_pass2` |

### Functions

| Function | Signature summary | Returns |
| :--- | :--- | :--- |
| `color_overlap_attenuation` | `(delta_s, *, lambda_host, lambda_neighbor, u_host, u_neighbor, b_eff_of_chi2, mode=...)` | Color attenuation $g_{\mathrm{col}}(\Delta s) \in [0, 1]$ |
| `two_disc_overlap_fraction` | `(R_b, R_h, R_n)` | Closed-form two-disc overlap $p_{\mathrm{2discs}} \in [0, 1]$ |
| `nfw_in_disc_overlap_fraction` | `(R_b, r_s, r_trunc, R_n, *, r_ap_host=None, f_bcg=0.0)` | Projected NFW-in-disc overlap $f_{\mathrm{ov}}^{\mathrm{NFW}} \in [0, 1]$ |
| `compute_neighbor_overlap_loss_distribution` | `(*, z, lambda_host_grid, phi_obs_dndlnlam_dV, color_coord, config=..., ...)` | Full `NeighborOverlapResult` via 1D FFT compounding |
