# Blind Random-Sky Calibration ($P(\lambda_{\mathrm{rnd}})$)

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/random_sky_calibration.py`) · `Layer 3: Selection` · `100% blind real-survey calibration`

Separates **single-galaxy halos** ($\nu_{\mathrm{1g}}$), **galaxy groups** ($\nu_{\mathrm{grp}}$), and **correlated large-scale structure** ($\sigma_{\mathrm{lss}}^2$, $\bar{b}_\lambda$) strictly from observed random-sky richnesses and disjoint-aperture pairs evaluated at each fixed selection threshold radius $R_{\mathrm{cut}} \equiv R_\lambda(\lambda_{\mathrm{cut}})$.

## Module

- Source: `src/redmapper_selfunc/selection/random_sky_calibration.py`
- Re-exported from: `redmapper_selfunc.selection`
- Layer boundary: Layer 3 (`selection/`) — imports only `utils/`, `cosmology/background.py`, `survey/aperture.py`, and sibling `selection/single_galaxy_jump_kernel.py`.
- Blind firewall: `RandomSkySightlineSample` enforces `extra="forbid"`, rejecting any simulation truth column (`M200m`, `halo_uid`, `lam_tr`, `z_cos`) at validation time.

## Physical decomposition

Along uncorrelated random lines of sight inside a fixed threshold aperture $R_{\mathrm{cut}}$, the total within-redshift richness variance decomposes into three additive physical pieces:

$$
\begin{aligned}
\mathrm{Var}(\lambda_{\mathrm{rnd}})
&= \langle\lambda_{\mathrm{rnd}},\lambda_{\mathrm{rnd}}\rangle_{\mathrm{1g}} \\
&\quad
+ \langle\lambda_{\mathrm{rnd}},\lambda_{\mathrm{rnd}}\rangle_{\mathrm{grp}} \\
&\quad
+ \langle\lambda_{\mathrm{lss}},\lambda_{\mathrm{lss}}\rangle.
\end{aligned}
$$

Two orthogonal axes govern this decomposition:

1. **Inside a single intercepted halo** ($\nu(\mathrm{d}w) = \nu_{\mathrm{1g}}(\mathrm{d}w) + \nu_{\mathrm{grp}}(\mathrm{d}w)$): single-galaxy halos contribute small jumps $w \le 1$ governed by the zero-parameter photometric jump shape $p_{\mathrm{1g}}(w)$, whereas galaxy groups contribute multi-member richness packets generating the skewed upper tail of $P(\lambda_{\mathrm{rnd}})$.
2. **Spatial clustering along the line of sight**: uncorrelated Poisson arrivals of both single-galaxy halos and galaxy groups generate the first two variance terms, while correlated large-scale structure modulates their arrival rate coherently across the aperture with fractional variance $\sigma_{\mathrm{lss}}^2 \equiv \langle \lambda_{\mathrm{lss}},\, \lambda_{\mathrm{lss}} \rangle / \lambda_{\mathrm{rnd}}^2$.

## Mathematical formulation

### 1. Blind redshift detrending

Inside wide redshift slices (such as $0.50 \le z < 0.65$), the mean random-sky richness $\bar{\lambda}_{\mathrm{rnd}}(z)$ varies deterministically with redshift. Fitting a blind centered polynomial of degree $d$ (default $d = 2$) directly to $(z_{\mathrm{rnd}}, \lambda_{\mathrm{rnd}})$ defines the detrended residuals:

$$
\delta\lambda_{\mathrm{rnd}}
= \lambda_{\mathrm{rnd}} - \bar{\lambda}_{\mathrm{rnd}}(z),
\qquad
\delta\lambda_{\mathrm{rnd,pair}}
= \lambda_{\mathrm{rnd,pair}} - \bar{\lambda}_{\mathrm{rnd}}(z),
$$

preventing redshift gradients from inflating the within-slice variance $\mathrm{Var}(\lambda_{\mathrm{rnd}})$ or the disjoint-aperture covariance.

### 2. Disjoint-aperture LSS variance extrapolation

Pairing random apertures separated by $R_{\mathrm{cal}} > 2\,R_{\mathrm{cut}}$ (default $R_{\mathrm{cal}} = 2.6\,R_{\mathrm{cut}}$, strictly disjoint with zero shared galaxies) isolates pure correlated-structure covariance:

$$
\langle \lambda_{\mathrm{rnd}}(0),\,
        \lambda_{\mathrm{rnd}}(R_{\mathrm{cal}}, 0) \rangle
= \lambda_{\mathrm{rnd}}^2\,\xi_{\lambda\lambda}(R_{\mathrm{cal}}, 0).
$$

Extrapolating back to zero separation gives the aperture-scale correlated-structure variance:

$$
\begin{aligned}
\langle \lambda_{\mathrm{lss}},\, \lambda_{\mathrm{lss}} \rangle
&= \alpha_{\mathrm{lss}}\,
   \langle \lambda_{\mathrm{rnd}}(0),\,
           \lambda_{\mathrm{rnd}}(R_{\mathrm{cal}}, 0) \rangle, \\
\alpha_{\mathrm{lss}}
&\equiv \frac{\xi^{WW}(0)}{\xi^{WW}(R_{\mathrm{cal}})},
\qquad
\sigma_{\mathrm{lss}}^2
= \frac{\langle \lambda_{\mathrm{lss}},\, \lambda_{\mathrm{lss}} \rangle}
       {\lambda_{\mathrm{rnd}}^2}.
\end{aligned}
$$

Two swappable backends compute $[W_\lambda \ast W_\lambda \ast w_z \ast w_z \ast \xi]$ on the exact same double-disc and Gaussian (or two-Gaussian core-plus-wing) line-of-sight window:

- **Cosmology-dependent mode (`CosmologyDependentLssConfig`, `mode="cosmology_dependent"`):**
  Evaluates the 3D matter correlation $\xi_{\mathrm{mm}}(r, z)$ via `CLensPy` (`TwoHaloTerm`) using either the **`nonlinear`** (default) or **`linear`** matter power spectrum, with optional physical halo exclusion below $r_{\mathrm{excl}} = 2\,R_{200\mathrm{m}}(m_{\mathrm{excl}}, z)$ ($m_{\mathrm{excl}} = 10^{13}\,h^{-1}\,M_\odot$). Accepts either a `CosmologyConfig` or an `astropy.cosmology.FlatLambdaCDM` instance directly, returns the effective richness bias

$$
\bar{b}_\lambda(z)
= \sqrt{\frac{\sigma_{\mathrm{lss}}^2}{\xi_{\mathrm{mm}}^{WW,\mathrm{ex}}(0)}},
$$

  and records an explicit fiducial-cosmology provenance string in `cosmology_note`.
- **Cosmology-free mode (`CosmologyFreeExpPLConfig`, `mode="cosmology_free_exppl"`):**
  Convolves the empirical 3D exponentially cut power law

$$
\xi_{\mathrm{lss}}(r)
= \left(\frac{r}{r_0}\right)^{-\gamma}
  \exp\!\left(-\frac{r}{r_{\mathrm{cut}}}\right),
$$

  with defaults $r_0 = 10\,h^{-1}\,\mathrm{Mpc}$, $\gamma = 1.63$, and $r_{\mathrm{cut}} = 60\,h^{-1}\,\mathrm{Mpc}$. This mode removes $P(k)$, $S_8$, the halo mass function, and halo bias completely and returns `b_bar_lambda = None`. When `sigma_pi_hiMpc` is omitted, a fixed flat $\Omega_{m,0} = 0.30$ geometric distance conversion maps `sigma_z_los` to comoving $h^{-1}\,\mathrm{Mpc}$; supplying an explicit `sigma_pi_hiMpc` removes even that geometric distance conversion.

### 3. 1D FFT Cox–Lévy + Log-Normal PDF and Multinomial MLE

On the uniform richness grid $x_k = k\,\Delta w$ ($k = 0, \dots, N_{\mathrm{FFT}} - 1$), single-galaxy halos carry mean richness $\lambda_{\mathrm{rnd,1g}} = f_{\mathrm{1g}}\,\lambda_{\mathrm{rnd}}$ with fixed jump shape $p_{\mathrm{1g}}(w)$, while galaxy groups carry mean richness $\lambda_{\mathrm{rnd,grp}} = (1 - f_{\mathrm{1g}})\,\lambda_{\mathrm{rnd}}$ via the canonical galaxy-group Lévy jump measure on $\alpha_{\mathrm{grp}} \in (-0.75, 4.0]$ ($\alpha_{\mathrm{grp}} > 0$ tempered Gamma; $-0.75 < \alpha_{\mathrm{grp}} \le 0$ tempered stable of index $-\alpha_{\mathrm{grp}}$), with optional lower and upper rank truncations `w_min_grp` and `w_max_grp`:

$$
\nu_{\mathrm{grp}}(\mathrm{d}w)
\propto w^{\alpha_{\mathrm{grp}} - 1}\,
        \exp\!\left(-\frac{w}{w_{\star,\mathrm{grp}}}\right)\,\mathrm{d}w,
\qquad
\sum_{k \ge 1} x_k\,\nu_{\mathrm{grp}}(x_k)
= \lambda_{\mathrm{rnd,grp}}.
$$

Exact cell integration of the richness-weighted measure $w\,\nu_{\mathrm{grp}}(\mathrm{d}w)$ via `gammainc(1 + alpha_grp, ...)` in `discrete_tempered_group_jump_weights` ensures exact continuity across $\alpha_{\mathrm{grp}} = 0$ and bit-for-bit parity with Step 2's `CoxLevyLogNormalKernelConfig`. Its exact discrete variance and third central moment are

$$
\begin{aligned}
\langle \lambda_{\mathrm{rnd}},\, \lambda_{\mathrm{rnd}} \rangle_{\mathrm{grp}}
&= \sum_{k \ge 1} x_k^2\,\nu_{\mathrm{grp}}(x_k), \\
\langle \lambda_{\mathrm{rnd}},\, \lambda_{\mathrm{rnd}},\,
        \lambda_{\mathrm{rnd}} \rangle_{\mathrm{grp}}
&= \sum_{k \ge 1} x_k^3\,\nu_{\mathrm{grp}}(x_k).
\end{aligned}
$$

Subordinating the combined compound-Poisson log-characteristic function $\ln \Phi_{\mathrm{cp}}(\omega) = \ln \Phi_{\mathrm{1g}}(\omega) + \ln \Phi_{\mathrm{grp}}(\omega)$ by a 1-bias Log-Normal LSS density factor $Y = \exp(s\,Z - \tfrac{1}{2} s^2)$ with $s^2 = \ln(1 + \sigma_{\mathrm{lss}}^2)$ yields the exact characteristic function

$$
\begin{aligned}
\Phi(\omega)
&= \mathbb{E}_Y\!\Bigl[
     \exp\!\bigl(
       Y\,[\ln \Phi_{\mathrm{1g}}(\omega)
         + \ln \Phi_{\mathrm{grp}}(\omega)]
     \bigr)
   \Bigr],
\end{aligned}
$$

evaluated via 32-node Gauss–Hermite quadrature, optionally averaged across 5 Gauss–Legendre nodes of $\bar{\lambda}_{\mathrm{rnd}}(z)$, and inverted via `np.fft.irfft`. Fitting the empirical histogram $P(\lambda_{\mathrm{rnd}})$ by Multinomial MLE constrains $(f_{\mathrm{1g}}, \alpha_{\mathrm{grp}}, w_{\star,\mathrm{grp}})$ directly (or two parameters $(f_{\mathrm{1g}}, \alpha_{\mathrm{grp}})$ when `lock_variance=True` locks the variance via the within-slice variance or observable $\langle \sum_i w_i^2 \rangle$). Calling `result.to_sightline_kernel_config_dict()` emits the exact dictionary consumed by Step 2's `CoxLevyLogNormalKernelConfig` with zero manual remapping.

## Blind inputs

| Field (`RandomSkySightlineSample`) | Physical meaning | Units | Required |
| :--- | :--- | :--- | :---: |
| `lambda_cut` | Fixed richness selection threshold setting $R_{\mathrm{cut}}$ | — | Yes |
| `z_min`, `z_max` | Redshift slice bounds $[z_{\min}, z_{\max})$ | — | Yes |
| `z_rnd` | Random-sightline redshifts | — | Yes |
| `lambda_rnd` | Raw non-negative random-sky richnesses at $R_{\mathrm{cut}}$ | — | Yes |
| `lambda_rnd_pair` | Disjoint-aperture partner richnesses at $R_{\mathrm{cal}}$ | — | For LSS lock |
| `r_cal_over_rcut` | Disjoint separation ratio $R_{\mathrm{cal}} / R_{\mathrm{cut}} > 2$ | — | Default 2.6 |
| `sum_w2` | Per-sightline single-galaxy sum $\sum_i w_i^2$ | — | Optional |

## Configuration options

| Class / Option | Meaning | Default |
| :--- | :--- | :--- |
| `CosmologyDependentLssConfig.power_spectrum` | `CLensPy` matter power spectrum (`"nonlinear"` or `"linear"`) | `"nonlinear"` |
| `CosmologyDependentLssConfig.exclusion_mass_hiMsun` | Halo exclusion mass scale setting $r_{\mathrm{excl}} = 2\,R_{200\mathrm{m}}$ | `1.0e13` |
| `CosmologyFreeExpPLConfig.r0_hiMpc`, `gamma`, `r_cut_hiMpc` | Cosmology-free 3D ExpPL correlation parameters | `10.0`, `1.63`, `60.0` |
| `sigma_z_los`, `wing_fraction`, `wing_sigma_ratio` | Core and optional second-Gaussian line-of-sight window | `0.055`, `0.0`, `2.0` |
| `RandomSkyCalibrationConfig.detrend_poly_deg` | Polynomial degree for blind $\bar{\lambda}_{\mathrm{rnd}}(z)$ detrending | `2` |
| `RandomSkyCalibrationConfig.n_fft` | Uniform 1D FFT richness grid length | `4096` |
| `RandomSkyCalibrationConfig.use_z_mixing` | 5-node Gauss–Legendre redshift-gradient averaging in PDF | `True` |
| `RandomSkyCalibrationConfig.lock_variance` | Toggle 2-parameter variance-locked hybrid MLE | `False` |

## Public API

| Symbol | Kind | Role |
| :--- | :--- | :--- |
| `RandomSkySightlineSample` | Pydantic `BaseModel` | Strictly blind random-sky observable input (`extra="forbid"`) |
| `RedshiftDetrendResult` | Pydantic dataclass | Centered polynomial trend $\bar{\lambda}_{\mathrm{rnd}}(z)$ and detrended residuals |
| `CosmologyDependentLssConfig` | Pydantic `BaseModel` | `CLensPy` LSS extrapolation (`nonlinear`/`linear`, fiducial cosmology) |
| `CosmologyFreeExpPLConfig` | Pydantic `BaseModel` | Cosmology-free 3D ExpPL LSS extrapolation (no $P(k)$/$S_8$/HMF/bias; optional explicit `sigma_pi_hiMpc`) |
| `LssExtrapolationConfig` | Discriminated Union | Swappable `mode`-discriminated LSS extrapolation schema |
| `LssExtrapolationResult` | Pydantic dataclass | Extrapolated $\alpha_{\mathrm{lss}}$, $\langle \lambda_{\mathrm{lss}}, \lambda_{\mathrm{lss}} \rangle$, $\sigma_{\mathrm{lss}}^2$, $\bar{b}_\lambda$, and `cosmology_note` |
| `CoxLevyPdfEvaluation` | Pydantic dataclass | 1D FFT PMF on `x_grid` with exact variance and $\mu_{3,\mathrm{grp}}$ components |
| `RandomSkyCalibrationConfig` | Pydantic `BaseModel` | Multinomial MLE, FFT grid, $z$-mixing, truncation bounds, and variance-lock settings |
| `RandomSkyCalibrationResult` | Pydantic dataclass | Complete Step-1 outputs plus `to_sightline_kernel_config_dict()` for Step 2 handoff |
| `detrend_random_richness_vs_redshift` | Function | Blind polynomial detrending removing slice redshift gradients |
| `extrapolate_disjoint_pair_lss_variance` | Function (`@timed`) | Disjoint-aperture ($R_{\mathrm{cal}} > 2\,R_{\mathrm{cut}}$) LSS extrapolation to zero separation |
| `discrete_tempered_group_jump_weights` | Function | Exact cell-integrated galaxy-group Lévy weights matching Step 2 |
| `evaluate_cox_levy_lognormal_pdf` | Function | 1D FFT Cox–Lévy + 1-bias Log-Normal PDF evaluator |
| `calibrate_random_sky_cox_levy` | Function (`@timed`) | Full blind Step-1 Multinomial MLE random-sky calibrator |
