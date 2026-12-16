"""Layer 4 kernels: adaptive-aperture slope, p_mem-invariant response, and Limber projection."""

from __future__ import annotations

from redmapper_selfunc.kernels.aperture_window import (
    bin_lob_quadrature,
    build_lam_rnd_spline,
    compute_blind_eta_R_spline,
    compute_pmem_invariant_kernels,
    gl_lambda_1h_nodes,
    gl_unit_nodes,
    pmem_color_quadrature,
)
from redmapper_selfunc.kernels.limber_projection import (
    annular_auto_integral,
    build_blind_xi_predictor,
)

__all__ = [
    "annular_auto_integral",
    "bin_lob_quadrature",
    "build_blind_xi_predictor",
    "build_lam_rnd_spline",
    "compute_blind_eta_R_spline",
    "compute_pmem_invariant_kernels",
    "gl_lambda_1h_nodes",
    "gl_unit_nodes",
    "pmem_color_quadrature",
]
