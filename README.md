# Degenerate Hopf bifurcation in the fractional-order Ma–Chen system

Numerical data and code for *Degenerate Hopf bifurcation and coexistence of three periodic solutions in a fractional-order financial system* by Yanzi Liu, Jiachi Tong and Min Shi.

The study asks when a common fractional order allows three small periodic solutions near the same Hopf point. It also compares the feedback gains for removing two solutions at a specified saving rate and for merging both folds.

## Equations and data

The dimensionless model is

```
D^alpha x = z + (y - a) x
D^alpha y = 1 - b y - x^2
D^alpha z = -x - c z
```

The variables x, y and z represent the interest rate deviation, investment demand and price deviation. The saving rate is a, the investment cost b and demand elasticity c. All data are generated from the model. There are no market observations or personal data.

The Caputo initial value problems use a finite history from zero. The periodic profiles use the Weyl equations with a whole-line periodic history. The three profiles in the Fourier and collocation calculations count distinct solutions up to a phase shift. A time series with three peak heights does not establish three coexisting solutions.

## Reproduce the figures

Use Python 3.9–3.12 with the pinned packages. The example below assumes a POSIX shell. A C++17 compiler with thread support is needed only for the full computation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 plots/redraw.py
```

The last command reads the included results and generates 13 PDF figures and corresponding PNG previews under `figures/`. It uses a noninteractive Matplotlib backend.

## Recompute the results

Run from the repository root in a fresh working copy with the environment above active.

```sh
sh reproduce.sh
```

This regenerates the numerical outputs and interval calculation records in place, compiles the integer-order solver under `tmp/` and redraws all figures. The pinned environment was tested with Python 3.9 on macOS. The last digits of floating-point results may depend on platform and libraries. Keep the decimal strings in the continuation and collocation scripts at full precision. The separation of the two folds in the reference example is only about 2.17e-10 in the saving rate.

## Locate a result

| Figure | Plot file stem | Data or calculation |
| --- | --- | --- |
| 1 | stability | `stability*.csv`, full-history time integration and root locus |
| 2–3 | peaks, orbits | `qr_*.csv`, `sel*.csv`, `fine*.csv`, integer-order maxima, traces and finite-time Lyapunov exponents |
| 4 | hopf_family | `hopf_family.npz`, continued family and three sections |
| 5 | direction | `direction_*.csv`, second harmonic and direction change |
| 6 | initial | `initial_caputo.csv`, `initial_stats.csv`, finite initial disturbances |
| 7 | locus | `locus_*.csv` and `proof/locus/`, simultaneous zeros of the two coefficients |
| 8–9 | wedge, profiles | `hopf_family.npz`, `profiles_*.csv` and independent `collocation_*.csv` |
| 10 | window | `window_*.csv`, finite-amplitude continuation and local expansion |
| 11 | transition | `plots/spectrum.py` evaluates the limiting characteristic equation. See `transition_*.csv` and `growth_bounds.csv` for related calculations |
| 12–13 | ctrl_response, feedback | `ctrl_*.csv` and `gain_profiles.csv`, feedback, folds and controlled responses |

CSV files have headers. Some derivatives or fold coordinates do not exist for all rows. Empty fields and NaN values mark such cases. The archive `results/hopf_family.npz` contains `phi` (phase in radians), `stats` (columns u, L, fundamental amplitude, angular frequency, maximum x, projected residual) and `field` (sample, component, phase). The components are x, 1/b − y and z. Here u = q/h, q is the squared modulus of the first rate coefficient, h = 1e-5 and L = 1e10 (a0 − a).

For the reference section, select the rows with m = 41 and event root_1 through root_3 in `results/collocation_events.csv`. The period is 2π/omega, the scaled mean deficit is 1e5 times mean_deficit, and lag_deg is in degrees. The corresponding periods round to 80.242, 79.899 and 79.413.

The `proof/` programs use Arb/Acb ball arithmetic through python-flint. The text records give numerical enclosures for specific estimates. Analytical hypotheses and derivations are separate from those calculations. The Fourier, time-stepping and plotting routines in `scripts/` and `plots/` also include ordinary floating-point computations.

OpenAI Codex assisted with development of numerical, verification and plotting code. Figures are rendered by Matplotlib from the equations and computed data.

## Cite this version

Yanzi Liu, Jiachi Tong and Min Shi (2026). *Fractional Ma–Chen financial system: numerical data and code*. Version 1.0.0. GitHub. [Versioned sources and data](https://github.com/YanziLiu/fractional-finance-hopf/tree/v1.0.0).
