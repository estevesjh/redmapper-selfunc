# Red-Sequence Color Model

`Python` · `redmapper-selfunc` (`src/redmapper_selfunc/survey/red_sequence.py`) · `Layer 2: Survey` · `< 1 ms/call`

Defines the survey characteristic apparent magnitude $m_\star(z)$, the red-sequence color coordinate $s(z)$, and the 4 disjoint color-offset bands $\Delta s = s_{\mathrm{gal}} - s_{\mathrm{cls}}$ used to separate 1-halo cluster members from line-of-sight interlopers.

## Module

- Source: `src/redmapper_selfunc/survey/red_sequence.py`

## Numerical framework

The 4 disjoint $\Delta s$ bands are: Core ($[-1.10, +1.10]$, width $2.20$), Blue-mid ($[-2.75, -1.10)$, width $1.65$), Red-mid ($(+1.10, +2.75]$, width $1.65$), and Far-wing ($[-5.78, -2.75) \cup (+2.75, +5.78]$, width $6.06$). The 1-halo color-band fractions are parameterized by three unconstrained logits relative to the Core band:

$$p_m = \frac{\exp(\ell_m)}{\sum_{j=0}^{3} \exp(\ell_j)}, \qquad \pi_{\mathrm{1h}, m} = \frac{p_m}{\Delta s_m}, \qquad \ell_0 \equiv 0.$$

## Configuration options

| Option | Meaning | Units | Reference value |
| :--- | :--- | :--- | :--- |
| `Delta_s_bands` | Disjoint $\Delta s$ intervals and widths | — | 4 bands (`core`, `blue_mid`, `red_mid`, `far_wing`) |
| `n_color_slices` | Uniform slices along $s(z)$ | — | 96 |
| `logit_f_blue_mid`, `logit_f_red_mid`, `logit_f_far_wing` | 1-halo color-band logits | — | $-1.7148, -1.5141, -2.8134$ |

## DataBlock inputs & outputs

| Entry | Meaning | Units / shape | Produced by / Consumed by |
| :--- | :--- | :--- | :--- |
| `color_coord_path` | Tabulated $s(z)$ relation | `(N_z,)` | Survey input / `annular_density.py` |
| `profiles/s_mid_list` | Color-slice midpoint coordinates | `(96,)` | `fullsky_stack.py` / `member_richness_inference.py` |
