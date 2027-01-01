# `redmapper-selfunc`

**Halo-model richness-density estimator and deconvolution pipeline for constraining the redMaPPer optical cluster selection function $P(\lambda_{\mathrm{ob}} \mid \lambda_{\mathrm{1h}})$.**

`redmapper-selfunc` implements the strictly blind 44-cell ($x = R/R_\lambda \le 20$) richness-density estimator from *The Halo Model of Optically Selected Galaxy Clusters* (Esteves et al. 2026, in prep.). It reads only standard optical survey catalogs (clusters, galaxies, `zred`, sky mask, and red-sequence color model) and outputs a self-contained **Output DataBlock** (`richness_field_stack.h5`, `selection_model.h5`, `cluster_catalog.fits`, `run_manifest.json`, and `timing_profile.json`).

```{toctree}
:maxdepth: 2
:caption: Getting Started

overview
installation
running
```

```{toctree}
:maxdepth: 2
:caption: DataBlock & Notation

data/datablock
data/notation_dictionary
```

```{toctree}
:maxdepth: 2
:caption: Physics Modules

cosmology/background
survey/red_sequence
survey/color_coordinate
survey/aperture
survey/footprint_mask
selection/single_galaxy_jump_kernel
selection/random_sky_calibration
selection/sightline_distributions
selection/sightline_kernel
selection/percolation
selection/neighbor_overlap
selection/host_recovery
selection/fixed_threshold_selection
selection/richness_correlation
kernels/correlation_models
kernels/aperture_window
kernels/limber_projection
richness_field/annular_density
richness_field/fullsky_stack
richness_field/radial_richness_profile
richness_field/profile_calibration
richness_field/member_deconvolution
```

```{toctree}
:maxdepth: 2
:caption: Validation

validation/survey_metrics
validation/simulation_metrics
```
