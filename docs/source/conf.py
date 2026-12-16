"""Sphinx configuration for redmapper-selfunc (sphinx_wagtail_theme + MyST)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

project = "redmapper-selfunc"
author = "Johnny H. Esteves"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_wagtail_theme",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "exclude-members": "__init__",
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = [
    "numpy",
    "scipy",
    "astropy",
    "h5py",
    "pydantic",
    "yaml",
    "typer",
    "fitsio",
    "hpgeom",
    "healsparse",
    "esutil",
    "camb",
    "clenspy",
    "redmapper",
    "smatch",
    "numba",
]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = False
napoleon_use_ivar = True

html_theme = "sphinx_wagtail_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_theme_options = {
    "project_name": "redmapper-selfunc",
    "github_url": "https://github.com/estevesjh/redmapper-selfunc/blob/main/docs/source/",
    "footer_links": (
        "GitHub|https://github.com/estevesjh/redmapper-selfunc,"
        "CLensPy|https://github.com/estevesjh/clenspy"
    ),
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "figs/*.mmd"]
