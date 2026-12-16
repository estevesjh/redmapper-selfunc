# Footprint Mask & `smatch` Visibility

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/survey/footprint_mask.py`) · `Layer 2: Survey` · `~0.35 s / slice, ~9.1 s / tile randoms (Cannon)`

Computes center visibility `fracgood` from the volume-limited survey mask, draws uniform $S^2$ random sightlines inside each HEALPix `nside=8` sky tile, and computes per-ring unmasked comoving areas exclusively via `esheldon/smatch`.

## Module

- Source: `src/redmapper_selfunc/survey/footprint_mask.py`
- External library: `smatch` and `hpgeom`. All RA/Dec spatial matching uses `smatch` exclusively (enforced by AST tests).

## Numerical framework

For each cluster or random sightline, mask pixels at `nside=1024` are matched in dynamic angular-radius bins via `smatch.match`. Resolved rings ($n_{\mathrm{pix,nom}} \ge n_{\min}$) normalize by total nominal pixels to account for footprint boundaries; unresolved inner rings fall back to the matched pixel mean or center visibility.

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `min_unmasked_pixels` | Minimum nominal mask pixels for resolved annular visibility | pixels | 4.0 |
| `cluster_fracgood_min` | Minimum ring and center visibility for science clusters | — | 0.50 |
| `random_fracgood_min` | Minimum center visibility for random sightlines | — | 0.85 |
