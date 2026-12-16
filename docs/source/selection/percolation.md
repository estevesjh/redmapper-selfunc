# Rank Percolation

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/percolation.py`) · `Layer 3: Selection` · `< 1 ms/call`

Models richest-first redMaPPer rank-percolation survival $S_{\mathrm{perc}}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}})$ and the outer annular exclusion window $w_{\mathrm{perc}}(x)$.

## Module

- Source: `src/redmapper_selfunc/selection/percolation.py`

## Numerical framework

Rank-percolation survival suppresses sightlines where projected richness exceeds the host-scaled threshold:

$$S_{\mathrm{perc}}(\lambda_{\mathrm{1h}}, \lambda_{\mathrm{2h}}) = \exp\!\left[-\left(\frac{\Delta\lambda_{\mathrm{exc}}}{k_{\mathrm{perc}}\,\lambda_{\mathrm{1h}}}\right)^{p}\right], \qquad \Delta\lambda_{\mathrm{exc}} = \lambda_{\mathrm{2h}} - c_{\mathrm{bg}}\lambda_{\mathrm{rnd}} \quad (\lambda_{\mathrm{2h}} > c_{\mathrm{bg}}\lambda_{\mathrm{rnd}}).$$

For $x > 1$, the outer radial exclusion dip is $w_{\mathrm{perc}}(x) = 1 - A_{\mathrm{perc}}\exp[-\tfrac{1}{2}((x - x_0)/\sigma_x)^2]$ with $w_{\mathrm{perc}}(x) = 1$ strictly inside $x \le 1$.

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `percolation_bkg_coeff` | Background threshold multiplier $c_{\mathrm{bg}}$ | — | 1.25 |
| `percolation_steepness` | Survival scale $k_{\mathrm{perc}}$ | — | 4.20 |
| `percolation_power_index` | Steepness exponent $p$ | — | 2.50 |
| `w_perc_x0`, `w_perc_sigma` | Outer dip center and width in $x = R/R_\lambda$ | — | 1.20, 0.35 |
