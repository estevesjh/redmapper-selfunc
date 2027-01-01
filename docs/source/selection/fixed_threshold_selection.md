# Fixed-Threshold Selection ($S_{kj}$) and Number Counts ($N_{ij}$)

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/fixed_threshold_selection.py`) · `Layer 3: Selection` · `Sub-millisecond forward matrix multiply`

Combines blind random-sky sightline distributions $P(\lambda_{\mathrm{2h}})$, 3D host recovery $P(\lambda_{\mathrm{1h}} \ge \Delta)$, and analytic color-stretch redshift selection $S_j(z \mid \lambda_{\mathrm{tr}})$ at fixed threshold apertures $R_{\mathrm{cut}} = R_\lambda(\lambda_{\mathrm{cut}})$ into the exact bin selection matrix $S_{kj}(\lambda_{\mathrm{tr}}, z)$. Supports both **cosmology-free direct forward deconvolution** of $\phi_{\mathrm{tr}}(\lambda_{\mathrm{tr}}, z)$ and **cosmology-dependent `CLensPy` HMF $\otimes$ swappable intrinsic HOD** cluster-count predictions $N_{ij}$.

## Module

- Source: `src/redmapper_selfunc/selection/fixed_threshold_selection.py`
- Re-exported from: `redmapper_selfunc.selection`
- Layer boundary: Layer 3 (`selection/`) — imports `cosmology/background.py` (`CLensPy` `TinkerMassFunction`), `survey/color_coordinate.py`, and `selection/sightline_distributions.py`.
- Blind firewall: `ObservedClusterCountsData` and all abundance/HOD Pydantic schemas enforce `extra="forbid"`, rejecting simulation truth keys at validation time.

## Public API

| Symbol | Kind | Role |
| :--- | :--- | :--- |
| `BinnedSelectionMatrix` | Pydantic dataclass | Precomputed $S_\lambda$, $S_k$, $S_j$, $S_{kj}$, single-aperture $\Delta\lambda_{\mathrm{2h}}$, $D_\lambda$, $\lambda_{\mathrm{ref},k}$, and fast forward predictor |
| `compute_cumulative_richness_selection` | Function (`@timed`) | Exact fixed-threshold cumulative selection $S_\lambda(\lambda_{\mathrm{cut}} \mid \lambda_{\mathrm{tr}}, z)$ |
| `compute_binned_selection_matrix` | Function (`@timed`) | Precomputes $S_{kj}(\lambda_{\mathrm{tr}}, z) = S_k(\lambda_{\mathrm{tr}}, z)\,S_j(z \mid \lambda_{\mathrm{tr}})$ |
| `ModifiedSchechterAbundanceConfig` | Pydantic `BaseModel` | 3- or 4-parameter Modified Schechter intrinsic richness abundance $\phi_{\mathrm{tr}}$ |
| `PenalizedLogSplineAbundanceConfig` | Pydantic `BaseModel` | Shape-free B-spline in $\ln\lambda_{\mathrm{tr}}$ with second-difference penalty $\mathcal{P}_{\mathrm{reg}}$ |
| `TrueRichnessAbundanceConfig` | Discriminated Union | Swappable `form`-discriminated abundance schema for cosmology-free deconvolution |
| `ObservedClusterCountsData` | Pydantic `BaseModel` | Strictly blind observed counts $N_{kj}^{\mathrm{obs}}$, footprint area, and optional $\mathbf{C}_{\mathrm{JK}}$ |
| `DeconvolvedAbundanceResult` | Pydantic dataclass | Best-fit $\phi_{\mathrm{tr}}$, $N_{kj}^{\mathrm{mod}}$, Bayes posterior $P(\lambda_{\mathrm{tr}}, z \mid k, j)$, $\Delta\lambda_{\mathrm{2h},kj}$, and $\Delta N_{\mathrm{2h},kj}$ |
| `deconvolve_true_richness_abundance` | Function (`@timed`) | Cosmology-free direct forward deconvolution under Poisson or jackknife likelihood |
| `Costanzi21PoissonHODConfig` | Pydantic `BaseModel` | Central-plus-satellite Poisson–LogNormal intrinsic HOD |
| `GammaHODConfig` | Pydantic `BaseModel` | Gamma intrinsic occupation ($\nu_h = \sigma_{\mathrm{intr}}^{-2}$) |
| `LogNormalHODConfig` | Pydantic `BaseModel` | Log-Normal intrinsic occupation around $\mu_{\mathrm{sat},0}(M / M_{\mathrm{piv}})^{\alpha_{\mathrm{sat}}}$ |
| `IntrinsicHODConfig` | Discriminated Union | Swappable `hod_type`-discriminated intrinsic HOD schema |
| `evaluate_intrinsic_hod_weights` | Function (`@timed`) | Exact cell-integrated HOD probability weights $P_{\mathrm{HOD}}(\lambda_{\mathrm{tr}} \mid M, z)$ |
| `ClusterCountsPredictionResult` | Pydantic dataclass | Cosmology-dependent $N_{ij}$, $S_{ij}(M, z)$, $\mathrm{d}^3 N / (\mathrm{d}\ln M\,\mathrm{d}z\,\mathrm{d}\Omega)$, and metadata |
| `predict_cluster_counts_hmf_hod` | Function (`@timed`) | `CLensPy` `TinkerMassFunction` $\otimes$ swappable HOD counts via vectorized `einsum` |

## Mathematical formulation

### 1. Exact fixed-threshold bin selection $S_{kj}$

Because enclosed richness increases monotonically with aperture radius, clearing a richness cut $\lambda_k$ is identical to clearing it at the fixed threshold radius $R_k = R_\lambda(\lambda_k)$:

$$
\begin{aligned}
S_\lambda(\lambda_k \mid \lambda_{\mathrm{tr}}, z)
&= \int_0^\infty \mathrm{d}\lambda_{\mathrm{2h}}\;
   P(\lambda_{\mathrm{2h}} \mid \lambda_{\mathrm{tr}}, z; \lambda_k) \\
&\quad \times
   P\bigl(\lambda_{\mathrm{1h}}
     \ge \lambda_k - \lambda_{\mathrm{2h}}
     \mid \lambda_{\mathrm{tr}}, z; \lambda_k\bigr).
\end{aligned}
$$

Richness-bin selection is $S_k(\lambda_{\mathrm{tr}}, z) = S_\lambda(\lambda_k) - S_\lambda(\lambda_{k+1})$, and analytic color-stretch photometric-redshift selection from `survey/color_coordinate.py` is

$$
\begin{aligned}
S_j(z \mid \lambda_{\mathrm{tr}})
&= F_{t,\nu_t}\!\left(
     \frac{s(z_j^{\max}) - s(z) - \mu_s}{\sigma_s(\lambda_{\mathrm{tr}})}
   \right) \\
&\quad - F_{t,\nu_t}\!\left(
     \frac{s(z_j^{\min}) - s(z) - \mu_s}{\sigma_s(\lambda_{\mathrm{tr}})}
   \right).
\end{aligned}
$$

Their product defines the combined bin selection matrix

$$
S_{kj}(\lambda_{\mathrm{tr}}, z)
\equiv S_k(\lambda_{\mathrm{tr}}, z)\,S_j(z \mid \lambda_{\mathrm{tr}}).
$$

### 2. Single-aperture convention for bin sightline bias $\Delta\lambda_{\mathrm{2h},k}$

While $S_k = S_\lambda(\lambda_k) - S_\lambda(\lambda_{k+1})$ is exact across distinct threshold apertures $R_k \ne R_{k+1}$, subtracting centered sightline expectations evaluated at two different apertures drops the aperture-growth term $[\mu_{\mathrm{2h}}(R_{k+1}) - \mu_{\mathrm{2h}}(R_k)]\,S_\lambda(\lambda_{k+1})$. To eliminate mixed-aperture edge artifacts, `compute_binned_selection_matrix` evaluates each richness bin's conditional sightline richness bias $\Delta\lambda_{\mathrm{2h},k}$, dispersion $D_{\lambda,k}$, and baseline mean $\mu_{\mathrm{2h},k}$ consistently at a single bin reference aperture $R_{\mathrm{ref},k} = R_\lambda(\lambda_{\mathrm{ref},k})$ (with $\lambda_{\mathrm{ref},k} = \sqrt{\lambda_k \lambda_{k+1}}$ for finite bins and $\lambda_{\mathrm{ref},k} = \lambda_k$ for an open upper bin):

$$
\begin{aligned}
p_{\mathrm{bin},k}(x)
&= P\bigl(\lambda_{\mathrm{1h}} \ge \lambda_k - x
     \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{ref},k}\bigr) \\
&\quad - P\bigl(\lambda_{\mathrm{1h}} \ge \lambda_{k+1} - x
     \mid \lambda_{\mathrm{tr}}, z; \lambda_{\mathrm{ref},k}\bigr), \\
\Delta\lambda_{\mathrm{2h},k}(\lambda_{\mathrm{tr}}, z)
&= \frac{\int_0^\infty \mathrm{d}x\;(x - \mu_{\mathrm{2h},k})\,
         P(x \mid R_{\mathrm{ref},k})\,p_{\mathrm{bin},k}(x)}
        {\int_0^\infty \mathrm{d}x\;
         P(x \mid R_{\mathrm{ref},k})\,p_{\mathrm{bin},k}(x)}.
\end{aligned}
$$

Both the numerator and denominator share the exact same sightline distribution $P(\lambda_{\mathrm{2h}} \mid R_{\mathrm{ref},k})$ and dispersion $D_{\lambda,k} = \mathrm{Var}(\lambda_{\mathrm{2h}} \mid R_{\mathrm{ref},k}) / \mu_{\mathrm{2h},k}$.

### 3. Cosmology-free mode: direct forward deconvolution of $\phi_{\mathrm{tr}}$

Holding $S_{kj}(\lambda_{\mathrm{tr}}, z)$ fixed from blind Steps 1–3 (with zero feedback loop into $\nu_{\mathrm{grp}}$), every forward count evaluation is a single matrix–vector product:

$$
N_{kj}^{\mathrm{mod}}(\boldsymbol{\theta})
= \Omega_{\mathrm{eff}}
  \int \mathrm{d}z \int_0^\infty \mathrm{d}\lambda_{\mathrm{tr}}\;
  \phi_{\mathrm{tr}}(\lambda_{\mathrm{tr}}, z;\, \boldsymbol{\theta})\,
  S_{kj}(\lambda_{\mathrm{tr}}, z),
$$

where $\Omega_{\mathrm{eff}}$ is the effective footprint solid angle in steradians and $\phi_{\mathrm{tr}}(\lambda_{\mathrm{tr}}, z) \equiv \mathrm{d}^3 N / (\mathrm{d}\lambda_{\mathrm{tr}}\,\mathrm{d}z\,\mathrm{d}\Omega)$ has units of $\mathrm{sr}^{-1}$ per unit $\lambda_{\mathrm{tr}}$ per unit $z$. Two swappable abundance models are provided:

- **Modified Schechter (`form="modified_schechter"`, default $\beta = 0.75$ matching Tinker08 $\otimes$ Poisson–LogNormal HOD tail curvature; $\beta = 1$ gives standard Schechter):**

$$
\phi_{\mathrm{tr}}(\lambda_{\mathrm{tr}}, z)
= \phi_\star
  \left(\frac{\lambda_{\mathrm{tr}}}{\lambda_\star}\right)^{-\gamma}
  \exp\!\left[
    -\left(\frac{\lambda_{\mathrm{tr}}}{\lambda_\star}\right)^{\beta}
  \right]
  \left(\frac{1 + z}{1 + z_{\mathrm{piv}}}\right)^{\gamma_z}.
$$

- **Penalized Log-Spline (`form="penalized_log_spline"`):** clamped B-spline basis in $\ln\lambda_{\mathrm{tr}}$ with second-difference roughness penalty

$$
\mathcal{P}_{\mathrm{reg}}(\mathbf{c})
= \frac{1}{2}\,\alpha_{\mathrm{reg}}
  \sum_{m} (c_{m+2} - 2 c_{m+1} + c_m)^2.
$$

Fitting $\phi_{\mathrm{tr}}$ under exact Poisson deviance (`likelihood_mode="poisson"`) or jackknife Gaussian likelihood (`likelihood_mode="jackknife"`) yields the normalized Bayes posterior and weak-lensing sightline bias products:

$$
\begin{aligned}
P(\lambda_{\mathrm{tr}}, z \mid k, j)
&= \frac{\Omega_{\mathrm{eff}}}{N_{kj}^{\mathrm{mod}}}\,
   \phi_{\mathrm{tr}}(\lambda_{\mathrm{tr}}, z)\,
   S_{kj}(\lambda_{\mathrm{tr}}, z), \\
\Delta N_{\mathrm{2h},kj}
&= \frac{\Delta\lambda_{\mathrm{2h},kj}}{D_{\lambda,kj}}.
\end{aligned}
$$

### 4. Cosmology-dependent mode: `CLensPy` HMF $\otimes$ swappable intrinsic HOD

Given a `CosmologyBundle` or `astropy.cosmology.FlatLambdaCDM` instance (explicitly recorded as a fiducial or trial cosmology in `cosmology_note`), `predict_cluster_counts_hmf_hod` evaluates `CLensPy`'s `TinkerMassFunction`, marginalizes over the chosen intrinsic HOD $P_{\mathrm{HOD}}(\lambda_{\mathrm{tr}} \mid M, z)$, and integrates counts via vectorized `np.einsum`:

$$
\begin{aligned}
S_{ij}(M, z)
&= \sum_{\lambda_{\mathrm{tr}}}
   P_{\mathrm{HOD}}(\lambda_{\mathrm{tr}} \mid M, z)\,
   S_i(\lambda_{\mathrm{tr}}, M, z)\,
   S_j(z \mid \lambda_{\mathrm{tr}}), \\
N_{ij}
&= \Omega_{\mathrm{eff}} \int \mathrm{d}z\,\mathrm{d}\ln M\,
   \frac{\mathrm{d}^3 N}{\mathrm{d}\ln M\,\mathrm{d}z\,\mathrm{d}\Omega}\,
   S_{ij}(M, z).
\end{aligned}
$$

| HOD variant (`hod_type`) | Physical form | Key parameters |
| :--- | :--- | :--- |
| `costanzi21_poisson` | Central $+1$ + satellite Poisson–LogNormal around $[(M - M_{\min}) / (M_1 - M_{\min})]^{\alpha_{\mathrm{sat}}}$ | `M_min_hiMsun`, `M_1_hiMsun`, `alpha_sat`, `sigma_intr` |
| `gamma_hod` | Gamma occupation with shape $\nu_h = \sigma_{\mathrm{intr}}^{-2}$ | `mu_piv`, `M_pivot_hiMsun`, `alpha_M`, `sigma_intr` |
| `lognormal_hod` | Log-Normal occupation around $\mu_{\mathrm{sat},0}(M / M_{\mathrm{piv}})^{\alpha_{\mathrm{sat}}}$ | `mu_sat_0`, `M_pivot_hiMsun`, `alpha_sat`, `sigma_ln` |
