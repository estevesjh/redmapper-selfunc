# Joint Blind Profile Calibration

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/richness_field/likelihood_profile_calibration.py`) · `Layer 6: Likelihood` · `~134.6 s / slice, ~160 s full-sky 4-worker wall (Cannon)`

Jointly calibrates the 1-halo radial profile, intrinsic Schechter richness function $\phi_{\mathrm{1h}}(\lambda_{\mathrm{1h}})$, and 2-halo sightline richness kernel $P(\lambda_{\mathrm{2h}} \mid \lambda_{\mathrm{1h}}, z)$ per redshift slice using only stacked 44-cell profiles and observed cluster counts.

## Module

- Source: `src/redmapper_selfunc/richness_field/likelihood_profile_calibration.py`

## Numerical framework

Alternates two L-BFGS-B optimization blocks over `n_outer_rounds = 2` rounds:
1. **Profile block (12 parameters):** 10 radial/mis-centering/color/percolation parameters plus $(\lambda_\star, \alpha_{\mathrm{sch}})$ with an external X-ray prior on $(f_{\mathrm{mis}}, \tau_{\mathrm{mis}})$ and analytically profiled Schechter amplitude $\phi_\star$.
2. **Sightline selection block (7 parameters):** $(\lambda_\star, \alpha_{\mathrm{sch}}, \lambda_{\mathrm{lss},20}, \beta_{\mu,\mathrm{2h}}, \sigma_{\ln\lambda_{\mathrm{2h}},20}, \gamma_{\sigma,\mathrm{2h}}, \beta_{\mathrm{local}})$ constrained by counts, weighted orthogonal stacked profiles, outer-ring scaling, $\xi_{\lambda\lambda}$ variance, and random-sky quantiles.

When `float_local_lambda_rnd = true`, a local background scaling $b_{\mathrm{bg}} = 1 + \delta b$ is profiled analytically per richness bin with Gaussian prior $\sigma_{b,\mathrm{stack}} = 0.03$.

## DataBlock outputs

Writes `/calibration_params/` and `/derived_profiles/` into `selection_model.h5`.
