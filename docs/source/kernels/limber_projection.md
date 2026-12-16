# Annular Limber Projection & Dispersion

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/kernels/limber_projection.py`) · `Layer 4: Kernels` · `~0.54 ms / call (Cannon)`

Evaluates the projected 2D annular auto-covariance Limber integral $I_{kk'}(z)$ from `CLensPy`'s nonlinear matter power spectrum and predicts the 2-halo richness dispersion $D_\lambda = \mathrm{Var}(\lambda_{\mathrm{2h}}) / \mu_{\mathrm{2h}}$ from random-sightline $\xi_{\lambda\lambda}$.

## Module

- Source: `src/redmapper_selfunc/kernels/limber_projection.py`
- External library: `CLensPy` (`PkGrid`).

## Numerical framework

For radial annuli $[R_{\mathrm{lo},k}, R_{\mathrm{hi},k}]$, the Limber covariance matrix is

$$I_{kk'}(z) = \int \frac{k\,\mathrm{d}k}{2\pi}\,P_{\mathrm{NL}}(k, z)\,W_k(k)\,W_{k'}(k), \qquad W_k(k) = \frac{2\,[R_{\mathrm{hi},k} J_1(k R_{\mathrm{hi},k}) - R_{\mathrm{lo},k} J_1(k R_{\mathrm{lo},k})]}{k\,(R_{\mathrm{hi},k}^2 - R_{\mathrm{lo},k}^2)}.$$

The blind variance of $\lambda_{\mathrm{2h}}$ at fixed aperture is $V_{\mathrm{fix}} = D_{\mathrm{shot}}\mu_{\mathrm{2h}} + \mu_{\mathrm{2h}}^2 \xi_{\lambda\lambda}^{\mathrm{rnd}}$, amplified by $(1 - \eta_R)^{-2}$ under adaptive-aperture scaling.
