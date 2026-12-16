# `redmapper-selfunc`

[![Documentation Status](https://readthedocs.org/projects/redmapper-selfunc/badge/?version=latest)](https://redmapper-selfunc.readthedocs.io/en/latest/?badge=latest)

Halo-model richness-density estimator and deconvolution pipeline for constraining the redMaPPer optical cluster selection function $P(\lambda_{\mathrm{ob}} \mid \lambda_{\mathrm{1h}})$ from the observed richness surface density field $n_\lambda(R, \pi)$ (44-cell $x = R/R_\lambda \le 20$ annular-color geometry).

**Blind Real-Survey Standard:** The Estimator (`src/redmapper_selfunc/`) consumes only optical survey observables (cluster catalog, galaxy catalog, `zred`, sky mask, and red-sequence color model) and writes a self-contained Output DataBlock (`richness_field_stack.h5`, `selection_model.h5`, `cluster_catalog.fits`, `run_manifest.json`, `timing_profile.json`). Real-survey diagnostics and mock truth comparisons live in the separate top-level `validation/` tree.

## Quickstart (macOS / Linux)

`redmapper/setup.py` links against GSL (`-lgsl -lgslcblas`) via `GSLI` and `GSLL`, and overrides `GSLI` if `CONDA_PREFIX` is set. Always unset `CONDA_PREFIX` before syncing:

```bash
unset CONDA_PREFIX CC CXX LDFLAGS CPPFLAGS
export CFLAGS="-O2"
export GSLI="$(brew --prefix gsl)/include"
export GSLL="$(brew --prefix gsl)/lib"
uv sync --extra dev --extra validation --extra docs
uv run pytest
```

## Quickstart (Harvard FASRC Cannon)

```bash
unset CONDA_PREFIX
module load gcc/12.2.0-fasrc01 gsl/2.7-fasrc01 python/3.12.11-fasrc02
export GSLI="$(gsl-config --prefix)/include"
export GSLL="$(gsl-config --prefix)/lib"
export UV_CACHE_DIR="/n/netscratch/stubbs_lab/Lab/jesteves/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/n/holylabs/stubbs_lab/Users/jesteves/.uv/python"
export UV_LINK_MODE=copy

uv sync --python 3.12 --extra dev --extra validation
.venv/bin/pytest
```

## CLI Entrypoint

```bash
redmapper-selfunc check-config configs/des_y3_fiducial.yaml
redmapper-selfunc measure-annular-profiles configs/des_y3_fiducial.yaml --tile-idx 0
redmapper-selfunc stack-fullsky-profiles configs/des_y3_fiducial.yaml
redmapper-selfunc estimate-selection-bias configs/des_y3_fiducial.yaml
redmapper-selfunc slurm submit configs/des_y3_fiducial.yaml --dry-run
```

## Documentation

Online physics and API documentation is hosted on Read the Docs:
https://redmapper-selfunc.readthedocs.io/en/latest/

Build the Sphinx documentation locally:

```bash
uv run sphinx-build -b html docs/source docs/build/html
```

## Attribution

Based on *"The Halo Model of Optically Selected Galaxy Clusters"* (Esteves et al. 2026, in prep.).
