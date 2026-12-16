# Aperture Geometry

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/survey/aperture.py`) · `Layer 2: Survey` · `< 1 ms/call`

Computes the comoving redMaPPer cluster aperture radius $R_\lambda(\lambda, z)$ and the gated 11-ring ($5 + 6$, $x = R/R_\lambda \in [0.20, 20.00]$) annular bounds and areas.

## Module

- Source: `src/redmapper_selfunc/survey/aperture.py`

## Numerical framework

The comoving richness radius follows Rykoff et al. (2014):

$$R_\lambda(\lambda, z) = (1 + z)\,\left(\frac{\lambda}{100}\right)^{0.2}\;h^{-1}\,\mathrm{Mpc}.$$

Each radial ring $k$ is gated strictly to $R \in [\max(x_k R_\lambda, R_{\min}), \min(x_{k+1} R_\lambda, R_{\max})]$ with $R_{\min} = 0.20\,h^{-1}\,\mathrm{Mpc}$ and $R_{\max} = 30.00\,h^{-1}\,\mathrm{Mpc}$, guarding against inverted outer rings ($R_{\mathrm{lo}} \ge R_{\mathrm{hi}}$) for rich high-redshift clusters.

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `R_min_hiMpc` | Hard inner comoving radius floor | $h^{-1}\,\mathrm{Mpc}$ | 0.20 |
| `R_max_hiMpc` | Hard outer comoving radius cap | $h^{-1}\,\mathrm{Mpc}$ | 30.00 |
| `R_over_Rlambda_edges` | 11 scaled-radius ring edges | — | `[0.20, ..., 1.00, ..., 20.00]` |
| `n_aperture_annuli` | Inner rings inside $x \le 1$ | — | 5 |
