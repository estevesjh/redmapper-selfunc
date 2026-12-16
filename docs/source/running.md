# Running the Pipeline

All strictly blind Estimator stages run through the `redmapper-selfunc` Typer CLI. Every command prints a sorted `@timed` runtime profile at completion.

## Subcommands

| Subcommand | Purpose |
| :--- | :--- |
| `redmapper-selfunc check-config <yaml>` | Validate YAML + INI schemas and optional input paths |
| `redmapper-selfunc measure-sightline-field <rm_yaml>` | Run `estevesjh/redmapper` non-iterative $\lambda_{\mathrm{tot}}(R, z)$ field |
| `redmapper-selfunc measure-annular-profiles <yaml> --tile-idx <k>` | Measure 44-cell ($x \le 20$) cluster and random densities for one sky tile |
| `redmapper-selfunc stack-fullsky-profiles <yaml>` | Pool sky tiles via Chan/Welford into `richness_field_stack.h5` |
| `redmapper-selfunc calibrate-profile <yaml>` | Joint blind calibration $\to$ `selection_model.h5` |
| `redmapper-selfunc infer-member-richness <yaml>` | Per-cluster $\lambda_{\mathrm{1h}}$ deconvolution $\to$ `cluster_catalog.fits` |
| `redmapper-selfunc estimate-selection-bias <yaml>` | End-to-end calibration $\to$ deconvolution + `run_manifest.json` |
| `redmapper-selfunc slurm submit \| status \| retry <yaml>` | Render/submit 3-stage Cannon DAG, inspect queue, retry missing tiles |

## Harvard FASRC Cannon Slurm DAG

Preview the rendered `.sbatch` files before submitting:

```bash
redmapper-selfunc slurm submit configs/des_y3_fiducial.yaml --dry-run
```

Submit the full 3-stage dependency chain (`measure-annular-profiles` array $\to$ `stack-fullsky-profiles` $\to$ `estimate-selection-bias`):

```bash
redmapper-selfunc slurm submit configs/des_y3_fiducial.yaml
redmapper-selfunc slurm status configs/des_y3_fiducial.yaml
```
