# Radial Richness Profile & Schur Covariance

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/richness_field/radial_richness_profile.py`) · `Layer 5: Richness Field` · `~3.17 ms / batch eval (58.3 s CPU total), ~0.65 s / slice context (Cannon)`

Evaluates the physical 44-cell forward model combining a 3D-truncated Einasto satellite profile, Gamma($k=2$) mis-centering via `CLensPy`, a linear 2-halo clustering baseline, 4-band color logits, outer percolation exclusion, and the Schur-conditioned covariance $\mathbf{C}_{\mathrm{1h}} + \mathbf{C}_{\mathrm{2h}\mid u}$.

## Module

- Source: `src/redmapper_selfunc/richness_field/radial_richness_profile.py`
- External library: `CLensPy` (`miscentered_sigma`, `TwoHaloTerm`, `BiasModel`).

## Numerical framework

The 2-halo covariance conditioned on the central aperture richness applies a damped rank-1 Schur update with eigenvalue floor:

$$\mathbf{C}_{\mathrm{2h}\mid u} = \mathbf{C}_{\mathrm{2h}}^{\mathrm{PD}} - \gamma_{\mathrm{schur}}\,\frac{\mathbf{c}_0 \mathbf{c}_0^\top}{\mathrm{Var}(\lambda_{\mathrm{2h}})},$$

with quadratic cap $\mathbf{c}_0^\top (\mathbf{C}_{\mathrm{2h}}^{\mathrm{PD}})^{-1} \mathbf{c}_0 \le 0.90\,\mathrm{Var}(\lambda_{\mathrm{2h}})$, damping $\gamma_{\mathrm{schur}} = 0.80$, and minimum eigenvalue floor $0.20\,\lambda_{\min,\mathrm{raw}}$.
