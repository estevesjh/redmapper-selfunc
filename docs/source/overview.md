# Architecture & Physics Overview

`redmapper-selfunc` separates the **strictly blind Estimator** (`src/redmapper_selfunc/`) from the **Validation Suite** (`validation/survey/` and `validation/simulations/`). No module inside `src/` ever imports `validation/`, reads simulation truth columns, calls CAMB directly, or uses `cKDTree`.

## Acyclic 9-Layer Hierarchy

1. **Layer 0 (`utils/`):** Pydantic YAML/INI config contracts, data products, `@timed` speed profiling, and atomic HDF5/FITS/JSON DataBlock I/O.
2. **Layer 1 (`cosmology/`):** `CLensPy` façade (`ComovingDistance`, `PkGrid`, `BiasModel`, `TwoHaloTerm`) with explicit $h^{-1}\,\mathrm{Mpc}$ conversions.
3. **Layer 2 (`survey/`):** Red-sequence $m_\star(z)$ and color coordinate $s(z)$, aperture radius $R_\lambda(\lambda, z)$, and `smatch`-only annular visibility `fracgood`.
4. **Layer 3 (`selection/`):** Correlated power-law sightline kernel $P(\lambda_{\mathrm{2h}} \mid \lambda_{\mathrm{1h}})$, Frame A $\mathrm{Corr}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}})$, Schechter abundance $\phi_{\mathrm{1h}}$, and rank-percolation survival $S_{\mathrm{perc}}$.
5. **Layer 4 (`kernels/`):** Self-calibrated adaptive-aperture slope $\eta_R$, $p_{\mathrm{mem}}$-invariant linear-response kernels $(K_{\mathrm{aper}}, K_{\mathrm{lss}})$, and annular Limber covariance integrals $I_{kk'}$.
6. **Layers 5–6 (`richness_field/`):** Sky-tile 44-cell density measurement (`smatch`), parallel Chan/Welford full-sky stacking, truncated Einasto + `CLensPy` mis-centering profile model, joint blind calibration, and per-cluster $\lambda_{\mathrm{1h}}$ deconvolution.
7. **Layer 7 (`drivers/`):** End-to-end Estimator orchestration and Harvard FASRC Cannon Slurm DAG rendering/submission.
8. **Layer 8 (`validation/`):** Separate real-survey diagnostics (`validation/survey/`) and simulation truth recovery + DM300 lensing checks (`validation/simulations/`).

## Dataflow Diagram

```text
Survey Catalogs (clusters, galaxies, zred, vlim_zmask, color_coord)
  └─> measure-annular-profiles (smatch, per sky tile) -> tile_*.h5
        └─> stack-fullsky-profiles (Chan/Welford)     -> richness_field_stack.h5
              └─> calibrate-profile (blind joint fit) -> selection_model.h5 (/calibration_params/)
                    └─> infer-member-richness         -> cluster_catalog.fits + selection_model.h5 (/bridge_params/)
                                                         + run_manifest.json + timing_profile.json
                                                               │
                    ┌──────────────────────────────────────────┴──────────────────────────────────────────┐
                    ▼                                                                                     ▼
        validation/survey/ (real data, blind)                                      validation/simulations/ (mock truth)
        - internal_consistency.py                                                  - richness_recovery.py
        - lensing_cross_check.py                                                   - lensing_selection_excess.py
        - multiwavelength_cross_check.py                                           - reference_parity.py
```
