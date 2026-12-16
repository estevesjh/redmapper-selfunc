# Host–Sightline Richness Correlation

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/sightline_kernel.py`) · `Layer 3: Selection` · `< 1 ms/call`

Computes the linear correlation $\mathrm{Corr}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}})$ induced by the shared adaptive aperture $R_\lambda(\lambda_{\mathrm{ob}})$ and maps it analytically to the log-space correlation $\rho_{12}$ entering the conditioned variance $\sigma_{y2 \mid y1}^2 = (1 - \rho_{12}^2)\,\sigma_{y2}^2$.

## Module

- Source: `src/redmapper_selfunc/selection/sightline_kernel.py` (`compute_frame_a_corr_1h_2h`, `corr_1h_2h_to_log_rho12`)

## Numerical framework

In the two-way coupled matched-filter model (`use_two_way_corr_1h_2h = true`), fluctuations in $\lambda_{\mathrm{1h}}$ and $\lambda_{\mathrm{2h}}$ couple through $\eta_1$ and $\eta_2 = \alpha_{\mathrm{rnd}} f_{\mathrm{cont}}$ ($\eta_1 + \eta_2 = \eta_R$):

$$V_1 = (1 - \eta_2)^2\sigma_1^2 + \eta_1^2\sigma_2^2, \qquad V_2 = \eta_2^2\sigma_1^2 + (1 - \eta_1)^2\sigma_2^2,$$

$$\mathrm{Corr}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}}) = \frac{\eta_2(1 - \eta_2)\sigma_1^2 + \eta_1(1 - \eta_1)\sigma_2^2}{\sqrt{V_1 V_2}}.$$

Cauchy–Schwarz guarantees $|\mathrm{Corr}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}})| \le 1$.

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `use_two_way_corr_1h_2h` | Enable two-way coupled correlation | — | `true` |
| `sigma_intr_1h` | Intrinsic fixed-aperture scatter of $\lambda_{\mathrm{1h}}$ | — | 0.25 |
| `delta_mis_slope`, `delta_mis_max` | Mis-centering richness drop model | — | 1.80, 0.50 |
| `corr_1h_2h_max` | Upper domain bound when clipping is enabled | — | 0.55 |
