"""Layer 2 survey modules: red-sequence color model, aperture geometry, and sky mask."""

from __future__ import annotations

from redmapper_selfunc.survey.aperture import (
    R_lambda_hiMpc,
    annular_areas_hiMpc2,
    effective_ring_bounds_hiMpc,
)
from redmapper_selfunc.survey.color_coordinate import (
    ColorStretchConfig,
    ColorStretchCoordinate,
    PhotoZColorStretchConfig,
    PhotoZColorStretchKernel,
    fit_photoz_kernel_from_specz,
    make_band_error_interpolator,
    photoz_quadrature_nodes,
    redshift_bin_selection_probability,
)
from redmapper_selfunc.survey.footprint_mask import (
    compute_annular_fracgood,
    lookup_zmask,
    sample_unit_sphere_randoms_tile,
)
from redmapper_selfunc.survey.red_sequence import (
    color_1h_bands_from_logits,
    color_offset_to_band,
    des_y3_mstar_z,
    gaussian_band_densities,
    interp_color_coord,
    load_color_coord_table,
    sigma_s_from_color_logits,
)

__all__ = [
    "ColorStretchConfig",
    "ColorStretchCoordinate",
    "PhotoZColorStretchConfig",
    "PhotoZColorStretchKernel",
    "R_lambda_hiMpc",
    "annular_areas_hiMpc2",
    "color_1h_bands_from_logits",
    "color_offset_to_band",
    "compute_annular_fracgood",
    "des_y3_mstar_z",
    "effective_ring_bounds_hiMpc",
    "fit_photoz_kernel_from_specz",
    "gaussian_band_densities",
    "interp_color_coord",
    "load_color_coord_table",
    "lookup_zmask",
    "make_band_error_interpolator",
    "photoz_quadrature_nodes",
    "redshift_bin_selection_probability",
    "sample_unit_sphere_randoms_tile",
    "sigma_s_from_color_logits",
]
