# Single-Galaxy Jump Distribution $p_{\mathrm{1g}}(w)$

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/single_galaxy_jump_kernel.py`) · `Layer 3: Selection` · `Zero-parameter blind photometry`

Computes the fixed-aperture single-galaxy richness jump distribution $p_{\mathrm{1g}}(w)$ and its exact moments directly from redMaPPer's own blind calibration files (`parfile` and `bkgfile`), evaluated at each selection threshold radius $R_{\mathrm{cut}} \equiv R_\lambda(\lambda_{\mathrm{cut}})$ with zero simulation labels and zero free parameters.

## Module

- Source: `src/redmapper_selfunc/selection/single_galaxy_jump_kernel.py`
- Re-exported from: `redmapper_selfunc.selection`
- Layer boundary: Layer 3 (`selection/`) — imports only `utils/`, `cosmology/background.py` (`CLensPy` $D_A(z)$), and `survey/aperture.py`.

## Public API

| Symbol | Kind | Role |
| :--- | :--- | :--- |
| `SingleGalaxyJumpConfig` | Pydantic `BaseModel` | Validated quadrature, filter, and FFT grid configuration |
| `SingleGalaxyJumpDistribution` | Pydantic dataclass | Normalized PMF `p_1g_pmf`, moments (`mean_w`, `w_eff_1g`, `m3_over_m1_1g`), and per-node diagnostics |
| `redmapper_radial_taper` | Function | Smooth radial aperture taper $\theta_r(R)$ |
| `redmapper_nfw_aperture_norm` | Function | Polynomial aperture normalization $n_{\mathrm{NFW}}(R_{\mathrm{cut}})$ |
| `redmapper_nfw_radial_filter` | Function | Normalized projected NFW radial filter $\Sigma_{\mathrm{NFW}}(R \mid R_{\mathrm{cut}})$ |
| `redmapper_schechter_luminosity_filter` | Function | Normalized Schechter luminosity filter $\phi(m_z \mid z)$ |
| `redmapper_luminosity_taper` | Function | Smooth luminosity-cut and depth completeness taper $\theta_i(m_z)$ |
| `redmapper_color_chisq_density` | Function | Color $\chi^2$ density $\rho(\chi^2 \mid N_{\mathrm{col}})$ |
| `single_galaxy_membership_weight` | Function | Guarded membership weight $w = p_{\mathrm{mem}}\,\theta_r\,\theta_i$ |
| `compute_single_galaxy_jump_distribution` | Function (`@timed`) | General blind phase-space pushforward using callable inputs and `CLensPy` $D_A(z)$ |
| `compute_single_galaxy_jump_distribution_from_redmapper` | Function (`@timed`) | Convenience wrapper accepting live `redmapper` `cfg`, `zredstr`, and `bkg` objects |
| `single_galaxy_moments` | Function | Compound-Poisson moments $(\lambda_{\mathrm{rnd,1g}},\, \langle \lambda_{\mathrm{rnd}}, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{1g}},\, \mu_{3,\mathrm{1g}})$ |
| `single_galaxy_characteristic_exponent` | Function | Exact 1D FFT log-characteristic exponent $\bar{N}_{\mathrm{1g}}[\widehat{p}_{\mathrm{1g}}(\omega) - 1]$ |

## Physical role in blind Step-1 calibration

Two distinct physical axes govern line-of-sight richness inside a fixed threshold aperture $R_{\mathrm{cut}}$:

1. **Inside a single intercepted halo** ($\nu(\mathrm{d}w) = \nu_{\mathrm{1g}}(\mathrm{d}w) + \nu_{\mathrm{grp}}(\mathrm{d}w)$): **single-galaxy halos** contribute small individual weights $w_i \in (0, 1]$, whereas **galaxy groups** deposit multiple red-sequence galaxies together from the same halo as one richness packet, generating the skewed upper tail of $P(\lambda_{\mathrm{rnd}})$.
2. **Spatial clustering along the line of sight** (uncorrelated vs. correlated structures): along **uncorrelated** random lines of sight ($\lambda_{\mathrm{rnd}}$), *both* single-galaxy halos and galaxy groups fall randomly into the cylinder and produce the 1-halo variance $\langle \lambda_{\mathrm{rnd}},\, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{1g}} + \langle \lambda_{\mathrm{rnd}},\, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{grp}}$ even without large-scale clustering; **correlated structures** (2-halo LSS, $\sigma_{\mathrm{lss}}^2$ and $\lambda_{\mathrm{lss}}$) cluster those *same* single-galaxy halos and galaxy groups across filaments and voids—producing the 2-halo LSS variance $\langle \lambda_{\mathrm{lss}},\, \lambda_{\mathrm{lss}} \rangle = (b_{\mathrm{1g}}\,\lambda_{\mathrm{rnd,1g}} + b_{\mathrm{grp}}\,\lambda_{\mathrm{rnd,grp}})^2\,\xi_{\mathrm{mm}}^{WW,\mathrm{ex}}(0)$—and boost their arrival rate around a host halo of mass $M$ via $1 + b(M, z)\,\bar{b}_\lambda(z)\,\xi_{\mathrm{mm}}^{W,\mathrm{ex}}$.

Because redMaPPer's background calibration table (`bkgfile`) already measures the survey sky density $b(m_z, \chi^2, z)$ across magnitude and red-sequence color distance, pushing $b(m_z, \chi^2, z)$ through redMaPPer's matched-filter weight $w(R, m_z, \chi^2)$ yields the normalized single-galaxy jump shape $p_{\mathrm{1g}}(w)$ strictly from survey photometry. Pairing this zero-parameter $p_{\mathrm{1g}}(w)$ with the correlated-structure variance $\sigma_{\mathrm{lss}}^2$ measured from displaced apertures ($R > 2\,R_{\mathrm{cut}}$) allows a 1D FFT Cox–Lévy fit to the observed 1-point histogram $P(\lambda_{\mathrm{rnd}})$ to separate the single-galaxy fraction $f_{\mathrm{1g}}$ and galaxy-group moments cleanly without simulation halo labels or noisy third-moment subtraction.

## Mathematical formulation

### 1. Fixed threshold aperture and radial filter

For each richness selection threshold $\lambda_{\mathrm{cut}}$ (for example, $\lambda_{\mathrm{cut}} \in \{20, 30, 45, 60\}$), redMaPPer fixes the physical transverse aperture radius and smooth radial boundary taper:

$$
\begin{aligned}
R_{\mathrm{cut}}
&= 1.0\,h^{-1}\,\mathrm{Mpc}\,
   (\lambda_{\mathrm{cut}} / 100)^{0.2}, \\
\theta_r(R)
&= \frac{1}{2}\left[1 + \mathrm{erf}\!\left(
     \frac{R_{\mathrm{cut}} - R}{\sqrt{2}\,r_\sigma}
   \right)\right],
\end{aligned}
$$

where $r_\sigma$ is redMaPPer's radial edge-smoothing width (integrating out to $R_{\max} = R_{\mathrm{cut}} + 5\,r_\sigma$).

### 2. Matched-filter signal density and physical background density

At redshift $z$, redMaPPer's three-dimensional cluster-member signal density factorizes over projected radius $R$, reference-band apparent magnitude $m_z$, and red-sequence color distance $\chi^2$:

$$
\begin{aligned}
u(R, m_z, \chi^2 \mid z; \lambda_{\mathrm{cut}})
&= \Sigma_{\mathrm{NFW}}(R \mid R_{\mathrm{cut}}) \\
&\quad \times \phi(m_z \mid z)\,\rho(\chi^2 \mid N_{\mathrm{col}}),
\end{aligned}
$$

where:
- $\Sigma_{\mathrm{NFW}}(R \mid R_{\mathrm{cut}}) = n_{\mathrm{NFW}}(R_{\mathrm{cut}})\,\Sigma_{\mathrm{NFW}}^{\mathrm{raw}}(R)$ is redMaPPer's projected NFW radial filter normalized inside $R_{\mathrm{cut}}$ (core radius $r_{\mathrm{core}} = 0.10\,h^{-1}\,\mathrm{Mpc}$, scale radius $r_s = 0.15\,h^{-1}\,\mathrm{Mpc}$);
- $\phi(m_z \mid z) = \phi_{\mathrm{Sch}}(m_z;\, \alpha_{\mathrm{lum}}, m_\star(z)) / \mathcal{N}_{\mathrm{lum}}(z)$ is the normalized Schechter luminosity filter down to $m_{\max}(z) = m_\star(z) - 2.5\log_{10} L_{\mathrm{ref}}$;
- $\rho(\chi^2 \mid N_{\mathrm{col}})$ is the $\chi^2$ probability density with $N_{\mathrm{col}}$ color degrees of freedom on $0 < \chi^2 < \chi^2_{\max}$.

RedMaPPer's background calibration table supplies the angular galaxy surface density $\Sigma_g(z, \chi^2, m_z)$ in units of $\mathrm{deg}^{-2}\,\mathrm{mag}^{-1}\,(\Delta\chi^2)^{-1}$. Converting to physical aperture units ($h^2\,\mathrm{Mpc}^{-2}\,\mathrm{mag}^{-1}\,(\Delta\chi^2)^{-1}$) via the angular diameter distance $D_A(z)$ gives:

$$
b(m_z, \chi^2, z)
= \frac{\Sigma_g(z, \chi^2, m_z)}{s_{\mathrm{Mpc}}(z)^2},
\qquad
s_{\mathrm{Mpc}}(z)
= \frac{\pi}{180}\,D_A(z).
$$

### 3. Single-galaxy membership weight

At fixed threshold richness $\lambda_{\mathrm{cut}}$, redMaPPer assigns a galaxy at $(R, m_z, \chi^2)$ the membership probability and effective richness contribution:

$$
p_{\mathrm{mem}}(R, m_z, \chi^2)
= \frac{\lambda_{\mathrm{cut}}\,u(R, m_z, \chi^2)}
       {\lambda_{\mathrm{cut}}\,u(R, m_z, \chi^2) + b(m_z, \chi^2, z)},
$$

$$
w(R, m_z, \chi^2)
= p_{\mathrm{mem}}(R, m_z, \chi^2)\,\theta_r(R)\,\theta_i(m_z),
$$

where $\theta_i(m_z)$ is redMaPPer's smooth luminosity-cut and survey-depth completeness weight (`calc_theta_i`, governed by $m_{\max}(z)$, photometric magnitude error $\sigma_m(m_z)$, and catalog limiting magnitude $m_{\mathrm{lim}}$).

### 4. Phase-space pushforward to $p_{\mathrm{1g}}(w)$

The expected number of background galaxies inside an infinitesimal cylinder volume element is:

$$
\mathrm{d}N_{\mathrm{bkg}}(R, m_z, \chi^2, z)
= 2\pi R\,\mathrm{d}R\; b(m_z, \chi^2, z)\,\mathrm{d}m_z\,\mathrm{d}\chi^2.
$$

Integrating over a redshift slice $[z_a, z_b)$ with normalized redshift distribution $p(z)$ and pushing $\mathrm{d}N_{\mathrm{bkg}}$ forward through the deterministic map $(R, m_z, \chi^2) \mapsto w(R, m_z, \chi^2)$ yields the normalized single-galaxy jump probability density:

$$
p_{\mathrm{1g}}(w \mid z_a, z_b; \lambda_{\mathrm{cut}})
= \frac{1}{\bar{N}_{\mathrm{bkg}}}
  \int_{z_a}^{z_b} \mathrm{d}z\,p(z)
  \int \mathrm{d}N_{\mathrm{bkg}}\;
  \delta_{\mathrm{D}}\!\bigl(w - w(R, m_z, \chi^2)\bigr),
$$

normalized over the visible support $w \ge w_{\min}$ ($w_{\min} = 10^{-3}$) by

$$
\bar{N}_{\mathrm{bkg}}
= \int_{z_a}^{z_b} \mathrm{d}z\,p(z)
  \int_{w \ge w_{\min}} \mathrm{d}N_{\mathrm{bkg}}.
$$

### 5. Single-galaxy moments and Cox–Lévy characteristic exponent

The $k$-th raw moment of a single-galaxy jump is

$$
\langle w^k \rangle_{\mathrm{1g}}
= \int_0^1 \mathrm{d}w\; w^k\,p_{\mathrm{1g}}(w),
\qquad k = 1, 2, 3.
$$

For a random-sky mean richness $\lambda_{\mathrm{rnd}}$ with field-galaxy share $\lambda_{\mathrm{rnd,1g}} = f_{\mathrm{1g}}\,\lambda_{\mathrm{rnd}}$, the mean single-galaxy arrival count is $\bar{N}_{\mathrm{1g}} = \lambda_{\mathrm{rnd,1g}} / \langle w \rangle_{\mathrm{1g}}$. The single-galaxy variance and third central moment entering the sightline decomposition

$$
\begin{aligned}
\mathrm{Var}(\lambda_{\mathrm{rnd}})
&=\langle\lambda_{\mathrm{rnd}},\lambda_{\mathrm{rnd}}\rangle_{\mathrm{1g}}\\
&+\langle\lambda_{\mathrm{rnd}},\lambda_{\mathrm{rnd}}\rangle_{\mathrm{grp}}\\
&+\langle\lambda_{\mathrm{lss}},\lambda_{\mathrm{lss}}\rangle
\end{aligned}
$$

follow directly as

$$
\begin{aligned}
\langle \lambda_{\mathrm{rnd}}, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{1g}}
&= \lambda_{\mathrm{rnd,1g}}\,
  \langle w^2 \rangle_{\mathrm{1g}} / \langle w \rangle_{\mathrm{1g}}, \\
\mu_{3,\mathrm{1g}}(\lambda_{\mathrm{rnd}})
&= \lambda_{\mathrm{rnd,1g}}\,
  \langle w^3 \rangle_{\mathrm{1g}} / \langle w \rangle_{\mathrm{1g}},
\end{aligned}
$$

where $\mu_{3,\mathrm{1g}}(\lambda_{\mathrm{rnd}}) \equiv \langle \lambda_{\mathrm{rnd}},\, \lambda_{\mathrm{rnd}},\, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{1g}}$.

Discretizing $p_{\mathrm{1g}}(w)$ onto the uniform 1D FFT richness grid ($w_n = n\,\Delta w$) gives the exact single-galaxy characteristic exponent with zero fitted shape parameters:

$$
\ln \mathbb{E}\!\left[e^{-i\omega\,\lambda_{\mathrm{rnd,1g}}}\right]
= \bar{N}_{\mathrm{1g}}\,\bigl[\widehat{p}_{\mathrm{1g}}(\omega) - 1\bigr],
$$

where $\widehat{p}_{\mathrm{1g}}(\omega)$ is the discrete Fourier transform of the normalized PMF $p_{\mathrm{1g}}[n]$.

> **Why $p_{\mathrm{1g}}(w)$ fixes the jump shape rather than $f_{\mathrm{1g}}$:** RedMaPPer's `bkgfile` records the *all-galaxy* sky density (single-galaxy halos and galaxy-group members combined), and individual galaxies inside galaxy groups follow nearly the same single-galaxy weight distribution as single-galaxy halos (within 1.5–6%). Consequently, $p_{\mathrm{1g}}(w)$ locks the **shape** of the single-galaxy component blindly, while fitting the observed 1-point histogram $P(\lambda_{\mathrm{rnd}})$ (with $\sigma_{\mathrm{lss}}^2$ fixed by displaced apertures at $R > 2\,R_{\mathrm{cut}}$) separates $f_{\mathrm{1g}}$ from the galaxy-group tail.

## Required inputs

Every input is a standard blind redMaPPer survey calibration product or cosmological distance—no simulation truth columns or mock projection priors enter the calculation.

| Input | Source (`redmapper` / config) | Physical meaning | Units | Typical DES Y3 / Buzzard QE v2.5 value |
| :--- | :--- | :--- | :--- | :--- |
| $\lambda_{\mathrm{cut}}$ | Science bin edges | Fixed threshold richness setting $R_{\mathrm{cut}}$ | — | $\{20, 30, 45, 60\}$ |
| $z \in [z_a, z_b)$, $p(z)$ | Redshift slice & random-sky $z$ distribution | Slice integration domain | — | $[0.20, 0.32)$, $[0.38, 0.50)$, $[0.50, 0.65)$ |
| $m_\star(z)$, $\alpha_{\mathrm{lum}}$, $\mathcal{N}_{\mathrm{lum}}(z)$ | `parfile` (`RedSequenceColorPar`) | Characteristic magnitude, Schechter slope, luminosity norm | mag / — | $\alpha_{\mathrm{lum}} = -1.0$, tabulated $m_\star(z)$ |
| $N_{\mathrm{col}}$, $\chi^2_{\max}$ | `parfile`, config (`chisq_max`) | Number of red-sequence colors and color cut | — | $N_{\mathrm{col}} = 3$ ($griz$), $\chi^2_{\max} = 20.0$ |
| $L_{\mathrm{ref}}$, $m_{\mathrm{lim}}$, $\sigma_m(m_z)$ | Config (`lval_reference`, `limmag_catalog`) | Luminosity threshold ($m_{\max}$) and depth taper $\theta_i(m_z)$ | $L_\star$, mag | $L_{\mathrm{ref}} = 0.2\,L_\star$, $m_{\mathrm{lim}} \approx 23.56$ |
| $r_\sigma$, $n_{\mathrm{NFW}}(R_{\mathrm{cut}})$ | Config (`rsig`), redMaPPer NFW polynomial | Radial boundary taper width and aperture NFW normalization | $h^{-1}\,\mathrm{Mpc}$ / — | $r_\sigma = 0.05\,h^{-1}\,\mathrm{Mpc}$ |
| $\Sigma_g(z, \chi^2, m_z)$ | `bkgfile` (`Background.sigma_g_lookup`) | Survey background galaxy surface density | $\mathrm{deg}^{-2}\,\mathrm{mag}^{-1}\,(\Delta\chi^2)^{-1}$ | Blind survey-trained lookup table |
| $D_A(z)$ | `CLensPy` / redMaPPer cosmology | Angular diameter distance converting $\mathrm{deg} \to h^{-1}\,\mathrm{Mpc}$ | $h^{-1}\,\mathrm{Mpc}$ | Flat $\Lambda\mathrm{CDM}$ |

## Numerical quadrature and edge-case guardrails

- **Quadrature grid:** Integrate across $[z_a, z_b)$ with 10-node Gauss–Legendre quadrature; evaluate 80 uniform radial nodes on $R \in [10^{-4},\, R_{\mathrm{cut}} + 5\,r_\sigma]$, 44 uniform magnitude nodes on $m_{\mathrm{lo}} \le m_z \le m_{\max} + 0.35$ (where $m_{\mathrm{lo}} = m_\star - 3.5$ for $m_\star - 3.5 > 12.2$ and $m_{\mathrm{lo}} = 12.2$ otherwise), and 64 hybrid $\chi^2$ bins (16 log-spaced on $[10^{-3}, 1]$ plus 48 linear on $[1, \chi^2_{\max}]$).
- **Non-finite `bkgfile` sentinel (`+inf`):** RedMaPPer's `Background.sigma_g_lookup` returns `+\infty` in unpopulated bright-magnitude cells. Always zero out non-finite entries in $\mathrm{d}N_{\mathrm{bkg}}$ (and set $p_{\mathrm{mem}} = 0$ there) before accumulating the histogram or moments.
- **Zero-bin handling for 1D FFT:** Histogram visible weights $w \ge 10^{-3}$ onto bin width $\Delta w = 0.05$ centered at $n\,\Delta w$, moving any mass in $(0, \Delta w / 2)$ into bin $n = 1$ so $p_{\mathrm{1g}}[0] = 0$. This guarantees every draw contributes strictly positive richness and prevents artificial zero-weight atoms from distorting $\bar{N}_{\mathrm{1g}}$.

## Configuration options (`SingleGalaxyJumpConfig`)

| Option | Meaning | Units | Default |
| :--- | :--- | :--- | :---: |
| `n_z_nodes` | Gauss–Legendre redshift nodes on $[z_a, z_b)$ | — | 10 |
| `n_r_nodes` | Uniform physical radial nodes on $[10^{-4},\, R_{\mathrm{cut}} + 5\,r_\sigma]$ | — | 80 |
| `n_mag_nodes` | Uniform apparent-magnitude nodes | — | 44 |
| `n_chi_log`, `n_chi_lin` | Log-spaced ($[10^{-3}, 1]$) and linear ($[1, \chi^2_{\max}]$) $\chi^2$ edges | — | 16, 48 |
| `dw` | Uniform 1D FFT richness grid spacing $\Delta w$ | — | 0.05 |
| `w_min` | Minimum visible single-galaxy weight included in $p_{\mathrm{1g}}(w)$ | — | 0.001 |
| `chisq_max` | Upper red-sequence color $\chi^2$ cut | — | 20.0 |
| `n_colors` | Red-sequence color degrees of freedom $N_{\mathrm{col}}$ | — | 3 |
| `alpha_lum` | Faint-end Schechter slope $\alpha_{\mathrm{lum}}$ | — | -1.0 |
| `lval_reference` | Reference luminosity threshold $L_{\mathrm{ref}}$ | $L_\star$ | 0.2 |
| `rsig_hiMpc` | Physical radial boundary smoothing scale $r_\sigma$ | $h^{-1}\,\mathrm{Mpc}$ | 0.05 |
| `limmag_catalog` | Reference-band catalog limiting magnitude $m_{\mathrm{lim}}$ | mag | 23.56 |
| `r_scale_hiMpc`, `r_core_hiMpc` | Physical NFW scale radius $r_s$ and flat core $r_{\mathrm{core}}$ | $h^{-1}\,\mathrm{Mpc}$ | 0.15, 0.10 |

## Validation benchmark (Buzzard QE v2.5)

Across all 12 redshift and threshold cells on 16 full-area Buzzard QE v2.5 tiles ($32{,}000$ random sightlines per slice, $\lambda_{\mathrm{cut}} \in \{20, 30, 45, 60\}$), locking $p_{\mathrm{1g}}(w)$ from blind `parfile` + `bkgfile` and $\sigma_{\mathrm{lss}}^2$ from $\bar{\lambda}_{\mathrm{rnd}}(z)$-detrended displaced apertures ($R = 2.6\,R_{\mathrm{cut}}$) in a 1-bias Log-Normal + Cox–Lévy 1D FFT fit to $P(\lambda_{\mathrm{rnd}})$ yields:

| Calibration variant | Median Err $\langle \lambda_{\mathrm{rnd}}, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{grp}}$ | Median Err $\langle \lambda_{\mathrm{rnd}}, \lambda_{\mathrm{rnd}}, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{grp}}$ | Median KS on $P(\lambda_{\mathrm{rnd}})$ | Median Err $P(\lambda_{\mathrm{rnd}} \ge 15)$ |
| :--- | :---: | :---: | :---: | :---: |
| Pure blind $p_{\mathrm{1g}}(w)$ + 1-bias LN PDF fit (3 params) | 2.4% | 3.2% | 0.0057 | 4.0% |
| Hybrid + observed $\langle \sum_i w_i^2 \rangle$ lock (2 params) | 3.5% | 3.2% | 0.0049 | 3.5% |
