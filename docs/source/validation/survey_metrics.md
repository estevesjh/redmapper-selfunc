# Real-Survey Blind Validation

`Python` · `redmapper-selfunc` (`validation/survey/`) · `Layer 8: Validation`

Standalone real-survey diagnostics that read the Output DataBlock (`selection_model.h5`, `cluster_catalog.fits`) with **zero simulation truth labels**:

- `validation/survey/internal_consistency.py`: Per-cluster reduced $\chi^2$ mode/median/tail fractions across richness bins and isolated vs. neighboring clusters, optimizer convergence, $\eta_R$, $\mathrm{Corr}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}})$, and $b_{\mathrm{bg}}$ stability.
- `validation/survey/lensing_cross_check.py`: Compares real stacked weak-lensing $\Delta\Sigma(R)$ profiles binned by $\lambda_{\mathrm{ob}}$ vs. deconvolved $\hat{\lambda}_{\mathrm{1h}}$.
- `validation/survey/multiwavelength_cross_check.py`: Matches `cluster_catalog.fits` via `smatch` against external SZ or X-ray catalogs to verify reduced mass-proxy scatter under $\hat{\lambda}_{\mathrm{1h}}$.
