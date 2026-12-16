# Sightline Richness Kernel

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/sightline_kernel.py`) · `Layer 3: Selection` · `~0.82 ms / batched call (24.8 s CPU total, Cannon)`

Evaluates the conditional 2-halo sightline richness distribution $P(\lambda_{\mathrm{2h}} \mid \lambda_{\mathrm{1h}}, z)$, the intrinsic Schechter richness abundance $\phi_{\mathrm{1h}}(\lambda_{\mathrm{1h}})$, and the total optical selection function $S_\lambda(\ge \lambda_{\mathrm{cut}} \mid \lambda_{\mathrm{1h}}, z)$.

## Module

- Source: `src/redmapper_selfunc/selection/sightline_kernel.py`

## Numerical framework

In Frame A (trial host of fixed member richness $\lambda_{\mathrm{1h}}$), the mean 2-halo sightline richness satisfies the fixed-point equation

$$\mu_{\mathrm{2h}}(\lambda_{\mathrm{1h}}, z) = \lambda_{\mathrm{rnd}}(\lambda_{\mathrm{1h}} + \mu_{\mathrm{2h}}, z) + \lambda_{\mathrm{lss},20}\left(\frac{\lambda_{\mathrm{1h}}}{20}\right)^{\beta_{\mu,\mathrm{2h}}},$$

solved in 5 fixed-point iterations with local-environment offset $a(\lambda_{\mathrm{1h}}) = \beta_{\mathrm{local}}\,\lambda_{\mathrm{rnd}}(\lambda_{\mathrm{1h}} + \mu_{\mathrm{2h}}, z)$ bounded to $[0.25, 2.20]$. The conditional log-mean $\mu_{y2}$ is inverted from the exact truncated shifted log-normal mean in 3 Newton steps.

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `lambda_lss_lambda20` | Correlated LSS richness at $\lambda_{\mathrm{1h}} = 20$ | — | 3.00 (free) |
| `beta_mu_2h` | Power-law slope of $\lambda_{\mathrm{lss}}$ with $\lambda_{\mathrm{1h}}$ | — | 0.55 (free) |
| `sigma_ln_lambda_2h_lambda20` | Log-scatter at $\lambda_{\mathrm{1h}} = 20$ | — | 0.60 (free) |
| `gamma_sigma_2h` | Richness evolution of log-scatter | — | 0.03 (prior $0.03 \pm 0.06$) |
| `beta_local_env` | Local-environment offset scaling | — | 0.25 (free) |
