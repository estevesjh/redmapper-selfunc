# Per-Cluster Member-Richness Deconvolution

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/richness_field/member_richness_inference.py`) · `Layer 6: Likelihood` · `~182.5 s / slice, ~251 s full-sky 4-worker wall (Cannon)`

Infers the posterior distribution $P(\lambda_{\mathrm{1h}} \mid \mathbf{n}_i, \lambda_{\mathrm{ob},i}, z_i)$ for every individual cluster using 2-fold out-of-sample cross-fitting, `smatch` multi-halo neighbor templates, 2-component deconvolution on $f_{\mathrm{cont}} = 1 - \lambda_{\mathrm{1h}} / \lambda_{\mathrm{ob}}$, and a compact power-law forward bridge.

## Module

- Source: `src/redmapper_selfunc/richness_field/member_richness_inference.py`
- External library: `smatch` for catalog neighbor matching (`neighbor_x_max`).

## Numerical framework

In each $(z, \lambda_{\mathrm{ob}})$ bin, clusters are split into two folds. On the training fold, per-cell shifted log-normal offsets $a_k$ minimize residual skewness of $Y_{ik} = \ln(n_{ik} / n_{\mathrm{bg},ik} + a_k)$, the empirical residual covariance $\mathbf{C}_Y$ is Hartlap-debiased, and a 2-component mixture prior on $f_{\mathrm{cont}}$ is fitted with KL regularization toward the calibrated prior. Out-of-sample posteriors are evaluated on the held-out fold via 96-point Gauss–Legendre quadrature, producing posterior mean, median, 3-point Lagrange mode, standard deviation, 16th/84th percentiles, and a fair posterior draw.

## DataBlock outputs

Writes `cluster_catalog.fits` and populates `/bridge_params/` and `/deconvolution_bins/` in `selection_model.h5`.
