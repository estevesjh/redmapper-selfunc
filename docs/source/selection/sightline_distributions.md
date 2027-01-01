# Swappable Sightline Richness Distributions

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/selection/sightline_distributions.py`) · `Layer 3: Selection` · `< 10 ms / call`

Provides a strictly blind Pydantic discriminated union (`SightlineDistributionConfig`, discriminated on `kernel_type` with `extra="forbid"`) so any optical selection function or cosmological likelihood can swap the conditional sightline richness distribution $P(\lambda_{\mathrm{2h}} \mid \mu_{\mathrm{2h}}, \dots)$ with a single configuration line.

## Module

- Source: `src/redmapper_selfunc/selection/sightline_distributions.py`
- Public entry points: `evaluate_sightline_distribution`, `parse_sightline_distribution_config`, `offset_lognormal_from_cumulants`, `discrete_tempered_group_jump_weights`, `SightlineDistributionConfig`, `SightlineDistributionResult`

## Physical decomposition and kernel families

Along every sightline, two physical axes remain strictly distinct:

1. **Halo-level composition:** individual intercepted halos split into **single-galaxy halos** ($\nu_{\mathrm{1g}}$, $w \le 1$) and **galaxy groups** ($\nu_{\mathrm{grp}}$, multiple red-sequence galaxies arriving together from the same halo).
2. **Spatial clustering along the line of sight:** uncorrelated random-sky sightlines intercept both single-galaxy halos and galaxy groups, whereas correlated large-scale structure ($\sigma_{\mathrm{lss}}^2$ or $\xi_{hh}^{WW}$) clusters those same halos coherently across filaments and voids.

All four families evaluate onto a uniform non-negative grid $\lambda_{\mathrm{2h}} \ge 0$ and return the density $P(\lambda_{\mathrm{2h}})$, cumulative distribution $F(x) = P(\lambda_{\mathrm{2h}} \le x)$, upper-tail exceedance probability $P(\lambda_{\mathrm{2h}} \ge x)$ (`upper_tail`), and exact analytical first three central moments ($\mu_{\mathrm{2h}}$, $\mathrm{Var}(\lambda_{\mathrm{2h}})$, $D_\lambda = \mathrm{Var}(\lambda_{\mathrm{2h}})/\mu_{\mathrm{2h}}$, and $\mu_3(\lambda_{\mathrm{2h}})$).

### 1. Cox–Lévy with Log-Normal LSS (`cox_levy_lognormal`)

Paper I default model. Conditional on a Log-Normal large-scale structure realization $G = \exp(\sigma_{\mathrm{ln}}\,Z - \tfrac{1}{2}\sigma_{\mathrm{ln}}^2)$ with $Z \sim \mathcal{N}(0, 1)$ and $\sigma_{\mathrm{ln}}^2 = \ln(1 + \sigma_{\mathrm{lss}}^2)$, the sightline richness follows an infinitely divisible jump process driven by $\nu(\mathrm{d}w) = \nu_{\mathrm{1g}}(\mathrm{d}w) + \nu_{\mathrm{grp}}(\mathrm{d}w)$:

$$
\Phi_{\mathrm{CL}}(\omega)
= \sum_{q=1}^{N_{\mathrm{GH}}} p_q\,
  \exp\!\Bigl(
    g_q\,\bigl[\ln\Phi_{\mathrm{1g}}(\omega)
              + \ln\Phi_{\mathrm{grp}}(\omega)\bigr]
  \Bigr),
$$

evaluated deterministically via 1D FFT (`irfft`) and 32-node Gauss–Hermite quadrature $(z_q, p_q)$. Here $\nu_{\mathrm{1g}}$ carries richness fraction $f_{\mathrm{1g}}\,\mu_{\mathrm{2h}}$ with single-galaxy jump PMF $p_{\mathrm{1g}}(w)$, while galaxy groups carry $(1 - f_{\mathrm{1g}})\,\mu_{\mathrm{2h}}$ under the canonical Step 1 Lévy jump-measure convention on $\alpha_{\mathrm{grp}} \in (-0.75, 4.0]$:

$$
\nu_{\mathrm{grp}}(\mathrm{d}w)
\propto w^{\alpha_{\mathrm{grp}} - 1}
  \exp\!\left(-\frac{w}{w_{\star,\mathrm{grp}}}\right)\mathrm{d}w,
\qquad w_{\mathrm{min,grp}} \le w \le w_{\mathrm{max,grp}}.
$$

- **Tempered stable** ($-0.75 < \alpha_{\mathrm{grp}} \le 0$): stability index $-\alpha_{\mathrm{grp}}$, cell-integrated via 8-node Gauss–Legendre quadrature.
- **Tempered Gamma** ($\alpha_{\mathrm{grp}} > 0$): Gamma shape $\alpha_{\mathrm{grp}}$, cell-integrated analytically via `gammainc`.
- When untruncated, both regimes share the continuous effective group weight $w_{\mathrm{eff,grp}} = (\alpha_{\mathrm{grp}} + 1)\,w_{\star,\mathrm{grp}}$. Setting `w_max_grp` (for example $w_{\mathrm{max,grp}} = \lambda_h$ under richest-first percolation) truncates $\nu_{\mathrm{grp}}(\mathrm{d}w)$ strictly to $w \le w_{\mathrm{max,grp}}$ while conserving $\mu_{\mathrm{2h}}$.

Writing the 1-halo (single-realization) jump variance and third central moment as $\langle \lambda_{\mathrm{2h}},\, \lambda_{\mathrm{2h}} \rangle_{\mathrm{1h}} = \int w^2\,\nu(\mathrm{d}w)$ and $\mu_{3,\mathrm{1h}} = \int w^3\,\nu(\mathrm{d}w)$, the exact unconditional central moments are

$$
\begin{aligned}
\mathrm{Var}(\lambda_{\mathrm{2h}})
&= \langle\lambda_{\mathrm{2h}},\lambda_{\mathrm{2h}}\rangle_{\mathrm{1h}}
  + \sigma_{\mathrm{lss}}^2\,\mu_{\mathrm{2h}}^2, \\
\mu_3(\lambda_{\mathrm{2h}})
&= \mu_{3,\mathrm{1h}}
  + 3\,\sigma_{\mathrm{lss}}^2\,\mu_{\mathrm{2h}}\,
    \langle\lambda_{\mathrm{2h}},\lambda_{\mathrm{2h}}\rangle_{\mathrm{1h}} \\
&\quad + \bigl(\sigma_{\mathrm{lss}}^6 + 3\,\sigma_{\mathrm{lss}}^4\bigr)\,
    \mu_{\mathrm{2h}}^3.
\end{aligned}
$$

### 2. Compound Negative Binomial (`compound_negative_binomial`)

First-principles counts-in-cells kernel. The intercepted halo count follows a Negative Binomial law with mean $\bar{N}_{\mathrm{2h}}$ and double-window halo auto-correlation $\xi_{hh}^{WW}$ ($\mathrm{Var}(k) = \bar{N}_{\mathrm{2h}} + \bar{N}_{\mathrm{2h}}^2\,\xi_{hh}^{WW}$), while each halo draws an independent weight from the mixture $p_w(w) = f_{\mathrm{1g}}\,p_{\mathrm{1g}}(w) + (1 - f_{\mathrm{1g}})\,p_{\mathrm{grp}}(w)$:

$$
\Phi_{\mathrm{CNB}}(\omega)
= \Bigl[
    1 + \bar{N}_{\mathrm{2h}}\,\xi_{hh}^{WW}\,
    \bigl(1 - \tilde{p}_w(\omega)\bigr)
  \Bigr]^{-1/\xi_{hh}^{WW}},
$$

with $\bar{N}_{\mathrm{2h}} = \mu_{\mathrm{2h}} / \langle w \rangle$ and $\xi_{hh}^{WW} \to 0$ reducing smoothly to the Compound Poisson limit. The galaxy-group kernel $p_{\mathrm{grp}}(w)$ supports two modes:

- `tempered_gamma`: truncated Gamma density $p_{\mathrm{grp}}(w) \propto w^{a_w - 1}\exp(-w / w_\star)$ on $w \ge w_{\mathrm{min}}$ (Bayesian multi-halo deblending).
- `schechter_beta`: integrated Schechter companion richness function convolved with the closed-form Beta aperture transmission kernel $p_{\mathrm{ap}}(u;\, a_{\mathrm{ap}}, b_{\mathrm{ap}})$ (raw projection):

$$
p_{\mathrm{grp}}(w)
= \frac{1}{Z_w}
  \int_{\lambda_{\mathrm{lo}}(w)}^{\infty}
  \left(\frac{\lambda_h}{\lambda_\star}\right)^{\alpha_{\mathrm{sch}}}
  \exp\!\left(-\frac{\lambda_h}{\lambda_\star}\right)
  p_{\mathrm{ap}}\!\left(\frac{w}{\lambda_h}\right)
  \frac{\mathrm{d}\lambda_h}{\lambda_h},
$$

where $\lambda_{\mathrm{lo}}(w) = \lambda_{\mathrm{min}}$ for $w < \lambda_{\mathrm{min}}$ and $\lambda_{\mathrm{lo}}(w) = w$ for $w \ge \lambda_{\mathrm{min}}$. Denoting the raw mixture moments by $m_r = \langle w^r \rangle$, the exact central moments are

$$
\begin{aligned}
\mathrm{Var}(\lambda_{\mathrm{2h}})
&= \bar{N}_{\mathrm{2h}}\,m_2
  + \xi_{hh}^{WW}\,\mu_{\mathrm{2h}}^2, \\
\mu_3(\lambda_{\mathrm{2h}})
&= \bar{N}_{\mathrm{2h}}\,m_3
  + 3\,\xi_{hh}^{WW}\,\mu_{\mathrm{2h}}\,\bar{N}_{\mathrm{2h}}\,m_2
  + 2\,(\xi_{hh}^{WW})^2\,\mu_{\mathrm{2h}}^3.
\end{aligned}
$$

### 3. Truncated Offset Log-Normal (`offset_lognormal`)

Smooth analytic density in $\ln(\lambda_{\mathrm{2h}} + b_0)$ truncated strictly to $\lambda_{\mathrm{2h}} \ge 0$ with positive additive offset $b_0 > 0$ and log-normal width $\sigma_{\mathrm{ln}} > 0$:

$$
\begin{aligned}
P(\lambda_{\mathrm{2h}})
&= \frac{1}{Z_0\,\sqrt{2\pi}\,\sigma_{\mathrm{ln}}}
   \frac{1}{\lambda_{\mathrm{2h}} + b_0} \\
&\quad \times \exp\!\left[
    -\frac{\bigl(\ln(\lambda_{\mathrm{2h}} + b_0) - \mu_0\bigr)^2}
          {2\,\sigma_{\mathrm{ln}}^2}
  \right],
\end{aligned}
$$

where $z_0 = (\ln b_0 - \mu_0)/\sigma_{\mathrm{ln}}$ and $Z_0 = \Phi(-z_0)$. When `mu_0` is omitted, $\mu_0$ is solved via damped Newton iteration so the truncated expectation equals $\mu_{\mathrm{2h}}$ to machine precision.

The zero-fit cumulant bridge `offset_lognormal_from_cumulants` maps the halo-multiplicity dispersion $w_{\mathrm{hod}}^{\mathrm{eff}}\,V_\lambda^{\mathrm{sq}}/V_\lambda$ and LSS variance $\sigma_{\mathrm{lss}}^2$ directly onto $(b_0, \sigma_{\mathrm{ln}})$ with zero free parameters:

$$
b_0^{\mathrm{pred}}
= \frac{w_{\mathrm{hod}}^{\mathrm{eff}}\,V_\lambda^{\mathrm{sq}}}
       {2\,V_\lambda\,\sigma_{\mathrm{lss}}^2},
\qquad
\sigma_0^{\mathrm{pred}}
= \sqrt{\ln\bigl(1 + \sigma_{\mathrm{lss}}^2\bigr)}.
$$

### 4. Literature Benchmarks (`emg_or_exponential`)

Supports two published benchmark parameterizations for direct comparisons inside `redmapper-selfunc`:

- **Costanzi-style zero-inflated / tail-calibrated exponential** (`variant="zero_inflated_exponential"`):

$$
P(\lambda_{\mathrm{2h}})
= f_0\,\delta_{\mathrm{D}}(\lambda_{\mathrm{2h}})
  + (1 - f_0)\,\tau\,
    \exp\!\bigl[-\tau\,(\lambda_{\mathrm{2h}} - \lambda_0)\bigr],
\qquad \lambda_{\mathrm{2h}} \ge \lambda_0.
$$

- **Grandis-style Exponentially Modified Gaussian** (`variant="emg"`): convolution of $\mathcal{N}(\mu_g, \sigma_g^2)$ with $\mathrm{Exp}(\tau)$, evaluated without overflow via the scaled complementary error function $\mathrm{erfcx}$. When `truncate_zero=True` (default), the density is restricted to $\lambda_{\mathrm{2h}} \ge 0$ and $\mu_g$ is inverted so the exact truncated mean equals $\mu_{\mathrm{2h}}$.

## When to choose each kernel

| `kernel_type` | Best suited for | Free shape controls | Computational cost |
| :--- | :--- | :--- | :--- |
| `cox_levy_lognormal` | Paper I blind random-sky calibration & full fixed-threshold $S_\lambda$ | $f_{\mathrm{1g}}, \alpha_{\mathrm{grp}}, w_{\star,\mathrm{grp}}, \sigma_{\mathrm{lss}}^2, w_{\mathrm{max,grp}}$ | ~2–5 ms (1D FFT + 32-node GH) |
| `compound_negative_binomial` | First-principles counts-in-cells validation (DES Y3 randoms, raw vs. deblended) | $f_{\mathrm{1g}}, \xi_{hh}^{WW}$, group kernel params | ~2–9 ms (1D FFT) |
| `offset_lognormal` | Fast likelihood loops, empirical percolation fits, or zero-fit cumulant bridge | $b_0, \sigma_{\mathrm{ln}}$ (or 0 via bridge) | < 0.3 ms (closed form) |
| `emg_or_exponential` | Apples-to-apples DES literature benchmarks (Costanzi+19, Grandis+21) | $f_0, \tau, \lambda_0$ or $\sigma_g, \tau$ | < 0.3 ms (closed form) |

## Configuration examples

Any configuration dictionary or JSON payload deserializes cleanly through `parse_sightline_distribution_config` or `evaluate_sightline_distribution`:

```python
from redmapper_selfunc.selection import (
    evaluate_sightline_distribution,
    offset_lognormal_from_cumulants,
)

# 1. Paper I default Cox-Levy + Log-Normal LSS (canonical alpha_grp <= 0, optional rank cap)
res_cl = evaluate_sightline_distribution(
    mu_2h=5.2,
    config={
        "kernel_type": "cox_levy_lognormal",
        "f_1g": 0.75,
        "alpha_grp": -0.50,
        "w_star_grp": 4.0,
        "sigma_lss_sq": 0.10,
        "w_max_grp": 20.0,
    },
)

# 2. Compound Negative Binomial (raw projection Schechter x Beta)
res_cnb = evaluate_sightline_distribution(
    mu_2h=4.49,
    config={
        "kernel_type": "compound_negative_binomial",
        "f_1g": 0.867,
        "group_kernel_type": "schechter_beta",
        "xi_hh_ww": 0.092,
    },
)

# 3. Zero-fit cumulant-bridged offset log-normal
cfg_oln = offset_lognormal_from_cumulants(
    mu_2h=5.16,
    w_eff_hod_vsq_over_v=0.884,
    sigma_lss_sq=0.0955,
)
res_oln = evaluate_sightline_distribution(mu_2h=5.16, config=cfg_oln)

# Evaluate upper-tail exceedance P(lambda_2h >= x) at member richness deficits
tail_probs = res_cl.exceedance_at([2.0, 5.0, 10.0, 15.0])
```

## Public API

| Symbol | Kind | Purpose |
| :--- | :--- | :--- |
| `SightlineDistributionConfig` | Discriminated union | Swappable Pydantic union discriminated on `kernel_type` (`extra="forbid"`) |
| `CoxLevyLogNormalKernelConfig` | Pydantic dataclass | Paper I Cox–Lévy (`p_1g`, canonical $\alpha_{\mathrm{grp}} \in (-0.75, 4.0]$, optional `w_max_grp`, $\sigma_{\mathrm{lss}}^2$) |
| `CompoundNegativeBinomialKernelConfig` | Pydantic dataclass | First-principles Compound Negative Binomial (`p_1g`, `tempered_gamma` / `schechter_beta`, $\xi_{hh}^{WW}$) |
| `OffsetLogNormalKernelConfig` | Pydantic dataclass | Truncated offset log-normal in $\ln(\lambda_{\mathrm{2h}} + b_0)$ on $\lambda_{\mathrm{2h}} \ge 0$ |
| `EmgOrExponentialKernelConfig` | Pydantic dataclass | Costanzi-style zero-inflated / tail-calibrated exponential and Grandis-style EMG |
| `SightlineDistributionResult` | Pydantic dataclass | Evaluated `grid_lambda`, `pdf`, `cdf`, `upper_tail`, exact moments, `exceedance_at(x)`, `pdf_at(x)` |
| `discrete_tempered_group_jump_weights` | Helper function | Cell-integrated canonical galaxy-group Lévy weights normalized to unit richness |
| `evaluate_sightline_distribution` | `@timed` function | Polymorphic dispatcher evaluating any `SightlineDistributionConfig` or dict |
| `offset_lognormal_from_cumulants` | Helper function | Zero-fit cumulant bridge mapping $(\mu_{\mathrm{2h}}, w_{\mathrm{hod}}^{\mathrm{eff}} V_\lambda^{\mathrm{sq}} / V_\lambda, \sigma_{\mathrm{lss}}^2)$ to $(b_0, \sigma_{\mathrm{ln}})$ |
| `parse_sightline_distribution_config` | Helper function | Strict dict / JSON deserializer backed by `TypeAdapter(SightlineDistributionConfig)` |
