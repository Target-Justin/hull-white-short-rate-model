# hull-white-short-rate-model

Simulation of the Vasicek and Hull-White short rate models, and Hull-White fitted to real yield curves: the public ECB AAA euro area curve (default) and a €STR OIS curve (Bloomberg data).

**The question: can a one-factor short rate model reproduce today's yield curve exactly, and what does it take?** Vasicek cannot: with a constant long-term mean, the curve it produces is fixed by its three parameters. Hull-White replaces the constant by a time-dependent drift θ(t), deduced from the initial curve, and then reproduces it for any mean reversion speed and volatility. This repository checks both statements numerically, by Monte Carlo.

It is the third step of a fixed income project:

1. **Bootstrap** of zero-coupon rates from French OATs and from €STR / SOFR OIS swaps (Bloomberg data).
2. **Nelson-Siegel-Svensson calibration** of these curves ([nelson-siegel-svensson-oat-calibration](https://github.com/Target-Justin/nelson-siegel-svensson-oat-calibration)).
3. **Hull-White** fitted to an NSS curve (this repository).

## Status

This repository is in progress: the Hull-White model is fitted to a market curve and validated, and the estimation of its parameters is the next step.

- [x] Vasicek: simulation, sensitivity to a and σ, moments and zero-coupon prices against closed forms
- [x] Hull-White: θ(t) from an NSS curve, Monte Carlo fit of the initial curve for several a and σ, noise vs discretisation bias over 50 seeds
- [x] Unit tests (pytest)
- [x] Public data: daily Svensson parameters of the ECB AAA euro area yield curve, September 2004 to December 2026
- [x] ECB curves as the default data, so that the repository runs without Bloomberg data
- [ ] Maximum likelihood estimation of a and σ (and of the market price of risk λ) on a history of curves, following Kladívko and Rusý (2023), with confidence intervals and residual diagnostics

## Contents

- [Vasicek](#vasicek)
- [Hull-White](#hull-white)
- [Results](#results)
- [Conventions](#conventions)
- [Project structure](#project-structure)
- [Usage](#usage)
- [References](#references)

## Vasicek

The short rate follows

$$dr_t = a\,(b - r_t)\,dt + \sigma\,dW_t$$

with a the mean reversion speed, b the long-term mean and σ the volatility. It is simulated with an Euler scheme:

$$r_{k} = r_{k-1} + a\,(b - r_{k-1})\,\Delta t + \sigma\sqrt{\Delta t}\;Z_k, \qquad Z_k \sim \mathcal{N}(0,1)$$

Three checks are run against closed forms:

- **Sensitivity to a and σ**: the higher a, the faster the paths are pulled back to b and the narrower their dispersion; σ widens the dispersion.
- **Moments**: the empirical mean and variance of r(t) over 10,000 paths stay within the Monte Carlo bands of the closed forms $E[r_t] = b + (r_0 - b)\,e^{-at}$ and $\mathrm{Var}[r_t] = \frac{\sigma^2}{2a}(1 - e^{-2at})$.
- **Zero-coupon curve**: the Monte Carlo price $P(0,T) = E\big[e^{-\int_0^T r_s ds}\big]$ matches the closed form $P(0,T) = e^{A(T) - B(T)\,r_0}$.

The last figure also shows the limit of the model: the Vasicek curve goes from r0 towards the long-term rate $b - \frac{\sigma^2}{2a^2}$, with a shape entirely set by four parameters. It cannot reproduce an arbitrary market curve, with humps at given maturities.

## Hull-White

Hull-White makes the drift time-dependent:

$$dr_t = \big(\theta(t) - a\,r_t\big)\,dt + \sigma\,dW_t$$

θ(t) is chosen so that the model reproduces the initial zero-coupon curve:

$$\theta(t) = \frac{\partial f^M(0,t)}{\partial t} + a\,f^M(0,t) + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right)$$

where $f^M(0,t)$ is the instantaneous forward rate of the market curve. The simulation starts at $r_0 = f^M(0,0)$: the initial short rate is not a parameter, it comes from the curve.

### Initial curve

The initial curve is an NSS curve. The NSS form gives the forward rate and its derivative in closed form, with $u_1 = t/\lambda_1$ and $u_2 = t/\lambda_2$:

$$f(0,t) = \beta_1 + \beta_2\,e^{-u_1} + \beta_3\,u_1 e^{-u_1} + \beta_4\,u_2 e^{-u_2}$$

$$\frac{\partial f(0,t)}{\partial t} = -\frac{\beta_2}{\lambda_1}e^{-u_1} + \frac{\beta_3}{\lambda_1}(1-u_1)\,e^{-u_1} + \frac{\beta_4}{\lambda_2}(1-u_2)\,e^{-u_2}$$

Both follow from $f(0,t) = \frac{\partial}{\partial t}\big[t\,y(t)\big]$, y being the NSS zero-coupon rate: the NSS zero-coupon rate is the average of the forward rate between 0 and t.

Two sources are available, chosen with `HW_SOURCE` in `config.py`:

- **ECB AAA euro area curve (default, public data).** The ECB publishes every business day the Svensson parameters of the yield curve of AAA-rated euro area central government bonds. The six daily series (β0 to β3, τ1, τ2) are stored in `data/ecb/` and renamed to the notation above when loaded: the ECB β0 to β3 become β1 to β4, τ1 and τ2 become λ1 and λ2. The date is set by `HW_ECB_DATE` (9 December 2026 by default). There is no curve on weekends and TARGET holidays: these dates are rejected with an explicit error.
- **€STR OIS curve (Bloomberg data, not versioned).** The €STR OIS curve of 2 October 2026, bootstrapped from Bloomberg swap quotes and calibrated with a Nelson-Siegel-Svensson model (weighted, two-step method) in the previous project. The curve, the date, the model, the weighting and the calibration method are chosen in `config.py`. Only NSS calibrations can be used: an NS calibration has no second hump, and is rejected with an explicit error.

## Results

The figures below use the ECB AAA curve of 9 December 2026. The same figures on the €STR curve are generated by `main.py` with `HW_SOURCE = "ois"`, but not versioned, as the curve is derived from Bloomberg data. Both curves give gaps of the same order (results on the €STR curve in brackets).

### Hull-White fits the initial curve

![Hull-White zero-coupon curve](results/hull_white/zero_coupon_curve_ecb.png)

With a = 0.1, σ = 1%, 10,000 paths and Δt = 0.02 (50 steps per year), the Monte Carlo zero-coupon curve (one seed) stays within **−1.1 and +1.4 bp** of the initial NSS curve from 0 to 30 years (€STR: −1.2 and +1.1 bp), inside the band of ±2 Monte Carlo standard errors (about ±2.8 bp at long maturities).

### For any a and σ

![Hull-White robustness](results/hull_white/zero_coupon_robustness_ecb.png)

The same check for a ∈ {0.05, 0.1, 0.5} and σ ∈ {0.5%, 1%, 2%} gives gaps between **−3.2 and +1.6 bp** for the nine pairs (€STR: −3.3 and +1.4 bp). The gap grows with σ (noisier Monte Carlo) and shrinks with a (less dispersed paths), but θ(t) absorbs both parameters: the curve is always recovered.

At σ = 0.5%, the gap slightly exceeds the ±2 SE band between about 0.2 and 5 years (by at most 0.5 bp): the Monte Carlo noise is so small there that the discretisation bias becomes visible. The next figure measures it.

### Monte Carlo noise vs discretisation bias

The figures above rely on a single seed: one realisation of the Monte Carlo noise, the same for every (a, σ). To separate this noise from a systematic error, the gap to the NSS curve is averaged over **50 seeds** (a = 0.1, σ = 1%, 10,000 paths each) and compared to the **discretisation bias**, measured with σ = 0: the model is then deterministic, its exact solution is r(t) = f(0, t), and the whole gap comes from the Euler scheme and the trapezoidal rule.

![Hull-White noise vs bias](results/hull_white/zero_coupon_seeds_ecb.png)

- **The Monte Carlo has a small systematic bias**, peaking at about +1.2 bp around 3 years and still about +0.6 bp at 30 years (€STR: +0.95 bp around 3-4 years, +0.5 bp at 30 years), significant over 50 seeds. It follows the discretisation bias at every maturity.
- **Once the discretisation bias is removed, no bias is left**: the corrected gap stays between −0.13 and +0.16 bp (€STR: −0.13 and +0.17 bp), within its ±2 standard errors band of the mean (about ±0.46 bp).
- **The discretisation bias is first order**: with σ = 0, the gap between r(t) and f(0, t) is 1.5 bp with 50 steps per year (€STR: 1.2 bp), and is halved each time the time step is halved. It is larger on the ECB curve, whose forward rate is steeper at the short end (λ1 ≈ 0.94 year).
- **The Monte Carlo standard error is correctly estimated**: the dispersion of the gap across seeds is within about 10% of the standard error computed for a single seed by the delta method.

Subtracting the σ = 0 bias is an approximation: the Euler scheme is linear in r, so the mean of the paths follows the same recursion as the deterministic path, but θ(t) depends on σ and the zero-coupon price is a mean of exponentials. The corrected gap shows that what is left is below the Monte Carlo noise.

### What Hull-White does not do

- **It reproduces the NSS curve, not the market prices.** Both initial curves are NSS fits: the ECB curve is itself a Svensson fit to AAA government bond yields, and on 2 October 2026 the €STR NSS fit is up to 7 bp away from the bootstrapped €STR rates, at the short end. These gaps come from the NSS calibration, not from Hull-White.
- **The mean of r(t) is not the forward curve.** Under the risk-neutral measure, $E[r_t]$ exceeds $f(0,t)$ by a convexity term $\frac{\sigma^2}{2a^2}(1 - e^{-at})^2$. The model reproduces bond prices, not the forward rates as forecasts of the short rate.

## Conventions

- **Rates** are continuously compounded and in decimal (0.03 = 3%). The NSS betas are stored in % in the data files (ECB series and NSS parameters file) and converted when loaded; the lambdas are in years.
- **Time** is in years, with a convention that depends on the source:
  - **ECB curve**: t is the maturity in years from the curve date, as published by the ECB. a and σ are expressed per year.
  - **€STR OIS curve**: t is an **ACT/360 year fraction from the settlement date** (T+2), as in the bootstrap: t = 0 is the settlement date, not the evaluation date. a and σ are therefore expressed per ACT/360 year.
- **Initial short rate**: $r_0 = f(0,0) = \beta_1 + \beta_2$. On the ECB curve, which is fitted to bonds with a residual maturity of 3 months or more, it is an extrapolation of the curve to t = 0, not an observed rate.
- **ECB parameters**: the curve is stable from day to day, but the individual parameters are not always: when λ1 and λ2 are close, the two humps offset each other and β3, β4 can take large values of opposite signs (β3 up to about 37% over 2004-2026). The parameters are used together, to build the curve, and are not interpreted one by one. λ1 is not always smaller than λ2.
- The zero-coupon rate $-\ln P(0,t)/t$ is undefined at t = 0, which is excluded from every curve.
- Monte Carlo: the integral of r is computed with the trapezoidal rule; the standard error of a rate is approximated by $SE(P)/(P\,t)$ (delta method).

## Project structure

```
├── config.py                 # all the parameters (Vasicek V_, Hull-White HW_)
├── main.py                   # runs every figure
├── pytest.ini
├── data/
│   ├── ecb/                  # daily Svensson parameters of the ECB AAA curve (one file per parameter)
│   └── ois_parameters_all.csv   # NSS parameters from the NSS project (not versioned)
├── results/
│   ├── vasicek/
│   └── hull_white/           # figures suffixed by the source (_ecb, _ois not versioned)
├── src/
│   ├── curves/
│   │   ├── nss_curve.py      # NSS forward, its derivative, zero-coupon rate
│   │   └── load_parameters.py   # loading of the ECB and OIS parameters
│   ├── utils/
│   │   ├── monte_carlo.py    # Monte Carlo zero-coupon prices and rates (any model)
│   │   └── plots.py          # short rate paths
│   ├── vasicek/
│   │   ├── vasicek.py        # simulation and closed forms
│   │   ├── sensitivity.py    # figures
│   │   ├── moments.py
│   │   ├── zero_coupon.py
│   │   └── run_vasicek.py
│   └── hull_white/
│       ├── hull_white.py     # theta(t) and simulation
│       ├── zero_coupon.py    # figures
│       └── run_hull_white.py
└── tests/
    ├── conftest.py           # ECB and OIS parameters shared by the tests
    ├── test_load_parameters.py
    ├── test_nss_curve.py
    ├── test_monte_carlo.py
    └── test_hull_white.py
```

Each model folder separates the computation (`vasicek.py`, `hull_white.py`) from the figures; what both models share is in `utils/`, and the curve formulas are separated from the loading of the data.

## Usage

Requirements: Python 3.10+, numpy, pandas, matplotlib, and pytest for the tests.

```bash
python main.py   # all the figures, saved in results/
pytest           # 29 tests
```

The repository runs as is on the ECB curve (`HW_SOURCE = "ecb"`, the default). To use the €STR OIS curve, copy the parameters file produced by the NSS project (`results/ois/ois_parameters_all.csv`) into `data/` and set `HW_SOURCE = "ois"` in `config.py`. Without this file, the 3 tests of the OIS loader are skipped and the other 26 run.

The tests check the loading of both sources (ECB history, rejection of a weekend date), the NSS formulas against finite differences and numerical integration, the Monte Carlo pricer on a constant short rate (exact result), the σ = 0 case and the first-order convergence of the Euler scheme, the fit of the initial curve for several (a, σ), and the input checks. The model tests run on the ECB curve.

## References

- Kladívko, K. and Rusý, T. (2023), *Maximum likelihood estimation of the Hull–White model*, Journal of Empirical Finance 70, 227-247. [doi:10.1016/j.jempfin.2022.12.002](https://doi.org/10.1016/j.jempfin.2022.12.002)
- European Central Bank, *Euro area yield curves*, daily Svensson parameters of the AAA curve (series `YC.B.U2.EUR.4F.G_N_A.SV_C_YM`). [ECB Data Portal](https://data.ecb.europa.eu/data/datasets/YC)
- Tuckman, B. and Serrat, A., *Fixed Income Securities*, chapters 7 to 9.
- Hull, J. C., *Options, Futures, and Other Derivatives*, Pearson, chapters on interest rate models.
