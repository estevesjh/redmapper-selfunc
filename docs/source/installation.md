# Installation

`redmapper-selfunc` is managed with [`uv`](https://docs.astral.sh/uv/) and targets Python 3.12. Because `estevesjh/redmapper` links against GSL (`-lgsl -lgslcblas`) via `GSLI` and `GSLL` (and overrides `GSLI` whenever `CONDA_PREFIX` is set), always unset `CONDA_PREFIX` before syncing.

## macOS (Homebrew GSL)

```bash
brew install gsl
unset CONDA_PREFIX CC CXX LDFLAGS CPPFLAGS
export CFLAGS="-O2"
export GSLI="$(brew --prefix gsl)/include"
export GSLL="$(brew --prefix gsl)/lib"
uv sync --extra dev --extra validation --extra docs
uv run pytest
```

## Harvard FASRC Cannon

```bash
unset CONDA_PREFIX
module load gcc/12.2.0-fasrc01 gsl/2.7-fasrc01 python/3.12.11-fasrc02
export GSLI="$(gsl-config --prefix)/include"
export GSLL="$(gsl-config --prefix)/lib"
export UV_CACHE_DIR="/n/netscratch/stubbs_lab/Lab/jesteves/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/n/holylabs/stubbs_lab/Users/jesteves/.uv/python"
export UV_LINK_MODE=copy

git clone git@github.com:estevesjh/redmapper-selfunc.git
cd redmapper-selfunc
uv sync --python 3.12 --extra dev --extra validation
.venv/bin/pytest
```
