# Output DataBlock Specification

The blind Estimator writes four standardized output files per run. Downstream `CLensPy` or CosmoSIS pipelines instantiate the optical selection function directly from the compact power-law and Schechter parameters stored in `selection_model.h5`.

| Output File | Format | Groups / Columns | Units & Role |
| :--- | :--- | :--- | :--- |
| `richness_field_stack.h5` | HDF5 | `/profiles/` (`n_lam_tot`, `n_lam_rnd`, `fracgood_ring`, `s_mid_list`), `/covariance/` (`cov_rnd_tot`, `cov_rnd_clust`, `c0_rnd_shot`, `c0_rnd_clust`, `xi_ll_rnd`, `D_shot`), `/randoms/` (`lam_rnd`, `var_rnd_tot`, `var_rnd_clust`), `/grid/` (`R_over_Rlambda_edges`, `Delta_s_bands`) | $h^2\,\mathrm{Mpc}^{-2}\,s^{-1}$ & dimensionless; full-sky stacked observables and covariances |
| `selection_model.h5` | HDF5 | `/calibration_params/` (per-$z$ profile, Schechter, sightline parameters, `b_bg_stack`, `eta_R_bins`, `opt_success`, `chi2_red_stack`), `/bridge_params/` (deconvolved power-law selection params), `/deconvolution_bins/` (2-component inverse params), `/derived_profiles/` (observed vs. modeled stacks) | $h^{-1}\,\mathrm{Mpc}$ & dimensionless; compact parametric selection model |
| `cluster_catalog.fits` | FITS | `cluster_idx`, `cluster_id`, `ra_deg`, `dec_deg`, `z_lam`, `lam_ob`, `R_lam_hiMpc`, `lam_1h_mean`, `lam_1h_median`, `lam_1h_mode`, `lam_1h_std`, `lam_1h_q16`, `lam_1h_q84`, `lam_1h_draw`, `lam_2h_mean`, `lam_2h_draw`, `f_1h_mean`, `chi2_profile`, `n_valid_rings`, `b_bg_local`, `n_neighbors`, `quality_flag` | deg, $h^{-1}\,\mathrm{Mpc}$, dimensionless; 1 row per science cluster |
| `run_manifest.json` + `timing_profile.json` | JSON | `git_commit`, package versions (`clenspy`, `redmapper`, `smatch`), config SHA-256, `@timed` breakdown (`calls`, `total_s`, `self_s`, `mean_ms`, `pct_wall`), plus `resolved_config.yaml` and `resolved_params.ini` | Full run provenance and speed profile |
