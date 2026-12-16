# Sky-Tile Annular Richness Density

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/richness_field/annular_density.py`) · `Layer 5: Richness Field` · `~79.6 s / tile, ~6.6 s / slice (Cannon)`

Measures the strictly blind 44-cell ($11$ scaled radial rings $x \in [0.20, 20.00]$ $\times$ $4$ disjoint $\Delta s$ bands) surface density $n_\lambda(x_k, \Delta s_m)$ around every cluster and $20\times$ unit-sphere random sightlines in one HEALPix `nside=8` sky tile.

## Module

- Source: `src/redmapper_selfunc/richness_field/annular_density.py`
- External library: `smatch`, `fitsio`, `hpgeom`.

## Numerical framework

Galaxies passing `CHISQ < 10`, `ZRED >= 0.05`, and $m_z \le m_\star(z_{\mathrm{cls}}) + 1.75$ are matched to clusters and randoms via `smatch.match`. Random sightlines are split 50/50 by galaxy ID parity (`g_id & 1`) to separate shot noise from large-scale-structure clustering covariance, and accumulated using Chan/Welford centered second moments to prevent catastrophic cancellation.

## DataBlock outputs

Writes `tile_<idx>_hp8_<pixel>.h5` (`SkyTileRichnessStack`) containing `/clusters/`, `/randoms/`, `/grid/`, and embedded `tile_timings_json`.
