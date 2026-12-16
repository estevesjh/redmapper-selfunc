"""Pydantic dataclasses defining the YAML run-setup configuration contract."""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field, field_validator
from pydantic.dataclasses import dataclass

_STRICT_CFG = ConfigDict(extra="forbid", validate_assignment=True)


@dataclass(config=_STRICT_CFG)
class RunMetadata:
    """Run identity, parameter INI reference, and parallelism settings.

    Attributes:
        name: Survey or dataset identifier (e.g. ``des_y3``).
        tag: Unique run tag used for output directory naming.
        finder_variant: Optical cluster finder variant (e.g. ``optical_default``).
        params_ini: Path to the selection-model INI file.
        seed: Random number generator seed.
        max_workers: Maximum worker processes for parallel redshift slices.
        profile_timings: Whether to record ``@timed`` speed statistics.
    """

    name: str
    tag: str
    params_ini: str
    finder_variant: str = "optical_default"
    seed: int = 20261216
    max_workers: int = Field(default=12, ge=1)
    profile_timings: bool = True


@dataclass(config=_STRICT_CFG)
class CosmologyConfig:
    """Flat-LCDM background and linear power-spectrum parameters.

    Attributes:
        H0: Hubble constant at z = 0 in km s^-1 Mpc^-1.
        Omega_m0: Total matter density parameter at z = 0.
        Omega_b0: Baryon density parameter at z = 0.
        sigma_8: Linear matter fluctuation amplitude in 8 h^-1 Mpc spheres.
        n_s: Primordial scalar spectral index.
    """

    H0: float = Field(default=70.0, gt=20.0, lt=120.0)
    Omega_m0: float = Field(default=0.30, gt=0.05, lt=0.95)
    Omega_b0: float = Field(default=0.048, gt=0.005, lt=0.20)
    sigma_8: float = Field(default=0.81, gt=0.30, lt=1.50)
    n_s: float = Field(default=0.96, gt=0.70, lt=1.20)

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter h = H0 / 100."""
        return self.H0 / 100.0


@dataclass(config=_STRICT_CFG)
class SurveyDataPaths:
    """Filesystem paths for strictly blind optical survey inputs and DataBlock outputs.

    Attributes:
        work_dir: Root working directory for the survey run.
        cluster_catalog: Path to the observed optical cluster catalog (FITS or NPZ).
        color_coord_path: Path to the red-sequence color-coordinate table s(z).
        sky_tile_manifest: Path to the HEALPix nside=8 sky-tile manifest JSON.
        vlim_zmask: Path to the volume-limited footprint mask (FITS or prep dir).
        galaxy_catalog_dir: Directory containing pixelized galaxy catalogs.
        zred_catalog_dir: Directory containing redMaPPer zred catalogs.
        sky_tile_profiles_dir: Directory storing per-tile HDF5 richness stacks.
        fullsky_stack_path: Path to the pooled full-sky richness stack (HDF5 or legacy NPZ).
        output_dir: Directory for the Output DataBlock and manifests.
        prep_dir: Optional directory containing pre-sorted mask arrays for Cannon tiles.
        color_midpoints_path: Optional fallback path for color-slice midpoints s_mid_list.
    """

    work_dir: str
    cluster_catalog: str
    color_coord_path: str
    sky_tile_manifest: str
    vlim_zmask: str
    galaxy_catalog_dir: str
    zred_catalog_dir: str
    sky_tile_profiles_dir: str
    fullsky_stack_path: str
    output_dir: str
    prep_dir: str | None = None
    color_midpoints_path: str | None = None


@dataclass(config=_STRICT_CFG)
class ColorBandSpec:
    """One disjoint red-sequence color-offset band in Delta s.

    Attributes:
        name: Band label (e.g. ``core``, ``blue_mid``, ``red_mid``, ``far_wing``).
        intervals: List of ``[lo, hi]`` intervals in dimensionless Delta s.
        width: Total integrated Delta s width of the band.
        is_red_sequence: True if the band belongs to the red-sequence core/wings.
    """

    name: str
    intervals: list[list[float]]
    width: float = Field(gt=0.0)
    is_red_sequence: bool = True


@dataclass(config=_STRICT_CFG)
class AnnularColorGrid:
    """Disjoint (R / R_lambda, Delta s) annular-color measurement geometry.

    Attributes:
        R_min_hiMpc: Hard inner comoving radius floor in h^-1 Mpc.
        R_max_hiMpc: Hard outer comoving radius cap in h^-1 Mpc.
        R_over_Rlambda_edges: Monotonic scaled-radius bin edges x = R / R_lambda.
        n_aperture_annuli: Number of inner annuli satisfying x <= 1.
        Delta_s_bands: Disjoint color-offset band definitions.
        n_color_slices: Number of uniform slices along the red-sequence coordinate s(z).
        min_unmasked_pixels: Minimum nominal mask pixels for resolved annular fracgood.
        cluster_fracgood_min: Minimum center and annular visibility for science clusters.
        random_fracgood_min: Minimum mask visibility for random sightlines.
        random_to_cluster_ratio: Number of random sightlines per cluster in each sky tile.
        n_random_sightlines_per_tile: Random sightlines saved per tile for quantile calibration.
    """

    R_min_hiMpc: float = Field(default=0.20, gt=0.0)
    R_max_hiMpc: float = Field(default=30.00, gt=1.0)
    R_over_Rlambda_edges: list[float] = Field(
        default_factory=lambda: [0.20, 0.28, 0.38, 0.52, 0.72, 1.00, 1.65, 2.72, 4.48, 7.39, 12.18, 20.00]
    )
    n_aperture_annuli: int = Field(default=5, ge=1)
    Delta_s_bands: list[ColorBandSpec] = Field(
        default_factory=lambda: [
            ColorBandSpec(name="core", intervals=[[-1.10, 1.10]], width=2.20, is_red_sequence=True),
            ColorBandSpec(name="blue_mid", intervals=[[-2.75, -1.10]], width=1.65, is_red_sequence=True),
            ColorBandSpec(name="red_mid", intervals=[[1.10, 2.75]], width=1.65, is_red_sequence=True),
            ColorBandSpec(
                name="far_wing", intervals=[[-5.78, -2.75], [2.75, 5.78]], width=6.06, is_red_sequence=False
            ),
        ]
    )
    n_color_slices: int = Field(default=96, ge=8)
    min_unmasked_pixels: float = Field(default=4.0, ge=1.0)
    cluster_fracgood_min: float = Field(default=0.50, ge=0.0, lt=1.0)
    random_fracgood_min: float = Field(default=0.85, ge=0.0, lt=1.0)
    random_to_cluster_ratio: float = Field(default=20.0, gt=0.0)
    n_random_sightlines_per_tile: int = Field(default=400, ge=0)

    @field_validator("R_over_Rlambda_edges")
    @classmethod
    def _check_monotonic_edges(cls, v: list[float]) -> list[float]:
        if len(v) < 2 or any(b <= a for a, b in zip(v[:-1], v[1:], strict=True)):
            raise ValueError("R_over_Rlambda_edges must be strictly increasing with >= 2 values")
        return v

    @property
    def n_rings(self) -> int:
        """Total number of radial annuli."""
        return len(self.R_over_Rlambda_edges) - 1

    @property
    def n_color_bands(self) -> int:
        """Total number of color-offset bands."""
        return len(self.Delta_s_bands)

    @property
    def n_cells(self) -> int:
        """Total number of disjoint (annulus, color-band) cells."""
        return self.n_rings * self.n_color_bands


@dataclass(config=_STRICT_CFG)
class RedshiftBinSpec:
    """One science redshift slice for calibration and member-richness inference.

    Attributes:
        covariance_bin_idx: Index into ``z_covariance_edges`` for random covariances.
        label: Short human-readable label (e.g. ``z020_035``).
        z_min: Lower redshift edge (inclusive).
        z_max: Upper redshift edge (exclusive).
        lambda_ob_min: Minimum observed richness used in stacked profile calibration.
    """

    covariance_bin_idx: Annotated[int, Field(ge=0)]
    label: str
    z_min: Annotated[float, Field(ge=0.0)]
    z_max: Annotated[float, Field(gt=0.0)]
    lambda_ob_min: float = Field(default=10.0, ge=5.0)


@dataclass(config=_STRICT_CFG)
class RedshiftRichnessBins:
    """Redshift and observed-richness binning definitions.

    Attributes:
        z_covariance_edges: Redshift edges used when accumulating random covariances.
        lambda_covariance_edges: Observed richness edges for random covariances.
        z_bins: Science redshift slices calibrated by the estimator.
        lambda_ob_edges: Observed richness edges for science bins.
        min_clusters_per_bin: Minimum cluster count required to include a bin.
        min_random_sightlines: Minimum random sightlines before falling back to adjacent bin.
    """

    z_covariance_edges: list[float]
    lambda_covariance_edges: list[float]
    z_bins: list[RedshiftBinSpec]
    lambda_ob_edges: list[float]
    min_clusters_per_bin: int = Field(default=30, ge=1)
    min_random_sightlines: int = Field(default=500, ge=10)


@dataclass(config=_STRICT_CFG)
class SlurmStageResources:
    """CPU, memory, and wall-time specification for one Slurm job stage.

    Attributes:
        cpus: Number of CPUs per task.
        mem_gb: Memory request in GiB.
        time: Wall-time limit formatted as ``HH:MM:SS``.
    """

    cpus: Annotated[int, Field(ge=1)]
    mem_gb: Annotated[int, Field(ge=1)]
    time: str


@dataclass(config=_STRICT_CFG)
class SlurmConfig:
    """Harvard FASRC Cannon Slurm submission settings.

    Attributes:
        account: Slurm billing account (e.g. ``stubbs_lab``).
        partition: Slurm partition (e.g. ``itc_cluster`` or ``test``).
        measure_profiles: Resources for the sky-tile array stage.
        stack_fullsky: Resources for the full-sky stacking stage.
        calibrate_estimator: Resources for calibration and member-richness inference.
        log_dir: Directory for Slurm stdout/stderr logs.
    """

    account: str
    partition: str
    measure_profiles: SlurmStageResources
    stack_fullsky: SlurmStageResources
    calibrate_estimator: SlurmStageResources
    log_dir: str


@dataclass(config=_STRICT_CFG)
class AnalysisConfig:
    """Top-level run configuration parsed from a survey YAML file.

    Attributes:
        run: Run identity, INI link, seed, and worker count.
        cosmology: Flat-LCDM cosmological parameters.
        paths: Input and Output DataBlock filesystem paths.
        profile_grid: Disjoint (R / R_lambda, Delta s) annular-color grid.
        binning: Redshift and richness binning specification.
        slurm: FASRC Cannon Slurm resource specification.
    """

    run: RunMetadata
    cosmology: CosmologyConfig
    paths: SurveyDataPaths
    profile_grid: AnnularColorGrid
    binning: RedshiftRichnessBins
    slurm: SlurmConfig
