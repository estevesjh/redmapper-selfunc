# Full-Sky Chan/Welford Stacker

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/richness_field/fullsky_stack.py`) · `Layer 5: Richness Field` · `~5.1 s HDF5 write, ~0.37 s read (Cannon)`

Pools all HEALPix `nside=8` sky-tile HDF5 stacks into a single full-sky `richness_field_stack.h5` using parallel Chan/Welford covariance merging and aggregates per-tile `@timed` speed statistics (min, median, p95, max).

## Module

- Source: `src/redmapper_selfunc/richness_field/fullsky_stack.py`

## Numerical framework

Given two disjoint tiles with counts $(n_A, n_B)$, means $(\boldsymbol{\mu}_A, \boldsymbol{\mu}_B)$, and centered second-moment matrices $(\mathbf{M}_{2,A}, \mathbf{M}_{2,B})$, the pooled sufficient statistics satisfy

$$\boldsymbol{\mu}_{AB} = \boldsymbol{\mu}_A + \frac{n_B}{n_A + n_B}\,\boldsymbol{\delta}, \qquad \mathbf{M}_{2,AB} = \mathbf{M}_{2,A} + \mathbf{M}_{2,B} + \frac{n_A n_B}{n_A + n_B}\,\boldsymbol{\delta}\boldsymbol{\delta}^\top,$$

where $\boldsymbol{\delta} = \boldsymbol{\mu}_B - \boldsymbol{\mu}_A$.

## DataBlock outputs

Writes `richness_field_stack.h5` with `/profiles/`, `/covariance/`, `/randoms/`, `/grid/`, and `tile_timing_summary_json`.
