# Symbol-to-Code Notation Dictionary

All symbols match *The Halo Model of Optically Selected Galaxy Clusters* (Esteves et al. 2026, in prep.).

| Symbol | Physical Meaning | Code Name | Units | Module |
| :--- | :--- | :--- | :--- | :--- |
| $\chi(z)$ | Comoving radial distance | `chi_hiMpc` | $h^{-1}\,\mathrm{Mpc}$ | `cosmology/background.py` |
| $P_{\mathrm{lin}}(k,z)$, $b(M,z)$ | Linear matter power spectrum & Tinker (2010) halo bias | `pk_lin`, `halo_bias_tinker10` | $\mathrm{Mpc}^3$ / — | `cosmology/background.py` |
| $w_{p,\mathrm{lin}}(R,z)$ | Linear projected matter correlation | `wp_lin_hiMpc` | $h^{-1}\,\mathrm{Mpc}$ | `cosmology/background.py` |
| $R$, $\pi$, $r$ | Transverse, line-of-sight, and 3D comoving separation | `R_hiMpc`, `pi_hiMpc`, `r_hiMpc` | $h^{-1}\,\mathrm{Mpc}$ | `survey/aperture.py` |
| $R_\lambda(\lambda,z)$, $x \equiv R/R_\lambda$ | Aperture radius & scaled transverse radius | `R_lam_hiMpc`, `R_over_Rlambda_edges` | $h^{-1}\,\mathrm{Mpc}$ / — | `survey/aperture.py` |
| $s(z)$, $\Delta s$ | Red-sequence color coordinate & offset | `s_color`, `Delta_s`, `s_mid_list` | — | `survey/red_sequence.py` |
| $f_{\mathrm{mask}}$ | Sky-mask aperture fraction ($1 - \mathrm{fracgood}$) | `f_mask`, `fg_ring` | — | `survey/footprint_mask.py` |
| $\eta_R$ | Adaptive-aperture slope $\mathrm{d}\lambda_{\mathrm{2h}}/\mathrm{d}\lambda$ | `eta_R` | — | `kernels/aperture_window.py` |
| $I_{kk'}(z)$ | Annular Limber auto-covariance integral | `annular_auto_integral` | $h^{-1}\,\mathrm{Mpc}$ | `kernels/limber_projection.py` |
| $\lambda_{\mathrm{ob}}, \lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}}$ | Observed, 1-halo member, and 2-halo sightline richness | `lam_ob`, `lam_1h`, `lam_2h` | — | `selection/sightline_kernel.py` |
| $\lambda_{\mathrm{rnd}}, \lambda_{\mathrm{lss}}$ | Random-sightline & correlated LSS richness | `lam_rnd`, `lambda_lss_lambda20` | — | `selection/sightline_kernel.py` |
| $n_\lambda(R,\pi)$ | Continuous richness surface density field | `n_tot_cell` | $h^2\,\mathrm{Mpc}^{-2}\,s^{-1}$ | `richness_field/annular_density.py` |
| $\xi_{\lambda\lambda}(R,\pi)$ | Richness overdensity autocorrelation | `xi_ll_rnd` | — | `richness_field/fullsky_stack.py` |
| $D_\lambda$, $\Delta N_{\mathrm{2h}}$ | Richness dispersion & excess companion halo count | `D_lam`, `dn_2h_eff` | — | `richness_field/likelihood_profile_calibration.py` |
| $S_\lambda(\ge \lambda_{\mathrm{cut}} \mid \lambda_{\mathrm{1h}})$ | Total optical selection function | `selection_function_S_lambda` | — | `selection/sightline_kernel.py` |
| $\mathrm{Corr}(\lambda_{\mathrm{1h}},\lambda_{\mathrm{2h}})$ | 1-halo to 2-halo richness correlation | `corr_1h_2h` | — | `selection/sightline_kernel.py` |
| $\phi_{\mathrm{1h}}(\lambda), \lambda_\star, \alpha_{\mathrm{sch}}$ | Intrinsic richness function & Schechter parameters | `schechter_phi_1h`, `lambda_star`, `alpha_schechter` | $\mathrm{sr}^{-1}$ / — | `selection/sightline_kernel.py` |
| $r_s, r_t, \alpha_E, f_{\mathrm{mis}}, \tau_{\mathrm{mis}}$ | Truncated Einasto radial profile & mis-centering params | `r_s_lambda20_hiMpc`, `r_t_lambda20_hiMpc`, `alpha_einasto`, `f_mis`, `tau_mis` | $h^{-1}\,\mathrm{Mpc}$ / — | `richness_field/radial_richness_profile.py` |
| $\Delta\Sigma_0, \Delta\Sigma_{\mathrm{opt}}$ | Mass-matched baseline & optically selected tangential shear | `DeltaSigma_0`, `DeltaSigma_opt` | $h\,M_\odot\,\mathrm{pc}^{-2}$ | `validation/simulations/lensing_selection_excess.py` |
