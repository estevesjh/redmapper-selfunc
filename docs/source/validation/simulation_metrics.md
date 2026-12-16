# Simulation Truth & DM300 Lensing Validation

`Python` · `redmapper-selfunc` (`validation/simulations/`) · `Layer 8: Validation`

Standalone simulation benchmarks that join external mock truth columns (Buzzard-QE v2.2) strictly outside `src/redmapper_selfunc/`:

- `validation/simulations/richness_recovery.py`: Evaluates $\hat{\lambda}_{\mathrm{1h}}$ fractional bias, RMS, $\sigma_{\log_{10} M}$, $\lambda_{\mathrm{2h}}$ correlation, and KS distance against true host richness.
- `validation/simulations/lensing_selection_excess.py`: Computes DM300 stacked tangential shear selection ratios $\Delta\Sigma_{\mathrm{opt}}(R) / \Delta\Sigma_0(R)$ against mass-matched baseline halos across 1-halo, transition, and 2-halo regimes.
- `validation/simulations/reference_parity.py`: Regression check comparing Output DataBlock metrics against verified Buzzard summary JSONs using `validation/simulations/configs/buzzard_reference.ini`.
