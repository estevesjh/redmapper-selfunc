# Adaptive-Aperture Slope & Response Kernels

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/kernels/aperture_window.py`) · `Layer 4: Kernels` · `~2.06 ms / call (Cannon)`

Self-calibrates the adaptive-aperture slope $\eta_R(\lambda_{\mathrm{ob}}, z)$ from the stacked richness field and builds the $p_{\mathrm{mem}}$-invariant 2-halo linear-response kernels $(K_{\mathrm{aper}}, K_{\mathrm{lss}})$.

## Module

- Source: `src/redmapper_selfunc/kernels/aperture_window.py`

## Numerical framework

The adaptive-aperture slope $\eta_R = \mathrm{Term}_1 + \mathrm{Term}_2$ combines the interior membership-probability response $p(1 - p)$ across the 5 inner annuli and central disc with the boundary inflow across $x = 1$ interpolated between rings 4 and 5. The 2-halo linear-response kernels are constructed directly from the blind random-sightline cross-covariances:

$$K_{\mathrm{aper}} = \frac{\mathbf{c}_{0,\mathrm{shot}}^{\mathrm{rnd}}}{\lambda_{\mathrm{rnd}}}\,w_{\mathrm{perc}}, \qquad K_{\mathrm{lss}} = \frac{f_{\mathrm{env}}\,\mathbf{c}_{0,\mathrm{clust}}^{\mathrm{rnd}}}{\lambda_{\mathrm{rnd}}}\,w_{\mathrm{perc}},$$

with Blue-mid and Red-mid wings symmetrized in $\mathbf{c}_{0,\mathrm{clust}}^{\mathrm{rnd}}$ and $(1 - \eta_R)^{-1}$ amplification restricted to the 3 red-sequence bands ($|\Delta s| \le 2.75$).

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `estimate_eta_R_from_randoms` | Self-calibrate $\eta_R$ from stacked profiles | — | `true` |
| `use_pmem_invariant_response` | Use $(K_{\mathrm{aper}}, K_{\mathrm{lss}})$ linear response | — | `true` |
| `eta_R_max` | Upper domain bound on $\eta_R$ | — | 0.55 |
