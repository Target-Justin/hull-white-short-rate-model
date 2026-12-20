# hull-white-short-rate-model

Maximum likelihood estimation of the Hull-White short rate model on two years of daily ECB curves, built on a simulation of the Vasicek and Hull-White models fitted to real yield curves (the public ECB AAA euro area curve by default, and a €STR OIS curve from Bloomberg data).

**The question: if Hull-White fits today's yield curve for any mean reversion speed a and volatility σ, what fixes them?** Not today's curve, but the way the curve moves from one day to the next. Following Kladívko and Rusý (2023), a, σ and the market price of risk λ are estimated by maximum likelihood on two years of daily ECB AAA curves, with confidence intervals, a validation on simulated data, and a diagnostic of why the estimation only converges with 6 tenors.

Before that, the repository builds the model: Vasicek, whose curve is fixed by its parameters, then Hull-White, whose time-dependent drift θ(t) fits the initial curve by construction. The fit is checked by Monte Carlo, separating the Monte Carlo noise from the discretisation bias of the Euler scheme.

It is the third step of a fixed income project, after the **bootstrap** of zero-coupon rates from French OATs and €STR / SOFR OIS swaps, and their **Nelson-Siegel-Svensson calibration** ([nelson-siegel-svensson-oat-calibration](https://github.com/Target-Justin/nelson-siegel-svensson-oat-calibration)).

## Key results

- **a and σ are well identified, λ is not.** On 510 daily ECB AAA curves (December 2024 to December 2026): a = 0.140 [0.093, 0.187], σ = 0.463% [0.422%, 0.503%], λ = 0.04 [−1.93, 2.01] (95% joint intervals).
- **The estimator recovers known parameters.** On 20 histories simulated with a = 0.1, σ = 0.5%, λ = 0.3, the mean of the estimates is 0.102, 0.500% and 0.25. λ has a dispersion of 0.57, of the same order as its standard error on the market data: it is poorly identified even on data that follow the model exactly.
- **6 tenors, not 11.** The ECB curves have six parameters: with 11 tenors, the covariance of the errors has a condition number of 6.9·10¹¹ and the optimiser never converges; with 6 tenors, 9.7·10².
- **The model explains part of the daily moves, mostly between 1 and 5 years.** The postcalibration errors have a standard deviation of 42% to 69% of that of the daily changes of the yields between 1 and 5 years, 83% at 10 years, and 97% at 3 months.
- **The residuals are not Gaussian, but barely autocorrelated.** Their excess kurtosis ranges from 1.5 to 5.3, and the Jarque-Bera test rejects normality for every series.
- **Hull-White fits the initial curve within the Monte Carlo noise**, once a first order discretisation bias of about 1.2 bp is removed.

![Log-likelihood profiles](results/estimation/likelihood_profile.png)

## Status

- [x] Vasicek and Hull-White: simulation, closed forms, Monte Carlo fit of the initial curve, noise vs discretisation bias
- [x] Public data: daily Svensson parameters of the ECB AAA euro area yield curve, September 2004 to December 2026 (default data, no Bloomberg data needed)
- [x] Maximum likelihood estimation of a, σ and λ following Kladívko and Rusý (2023), with Wald confidence intervals
- [x] Validation of the estimator on simulated histories, conditioning of the error covariance
- [x] Unit tests (pytest)
- [x] Residual diagnostics: normality and autocorrelation tests of the short rate residuals and of the errors

## Contents

- [Model](#model)
- [Maximum likelihood estimation](#maximum-likelihood-estimation)
- [Results](#results)
- [Conventions](#conventions)
- [Project structure](#project-structure)
- [Usage](#usage)
- [References](#references)

The derivations and the details of the simulation part are in [docs/theory.md](docs/theory.md).

## Model

**Vasicek**, $dr_t = a\,(b - r_t)\,dt + \sigma\,dW_t$, is simulated with an Euler scheme and checked against its closed forms (moments, zero-coupon prices). Its curve is set by its parameters: it cannot reproduce a market curve.

**Hull-White** makes the drift time-dependent, $dr_t = \big(\theta(t) - a\,r_t\big)\,dt + \sigma\,dW_t$, with θ(t) deduced from the forward rates $f^M(0,t)$ of the initial curve:

$$\theta(t) = \frac{\partial f^M(0,t)}{\partial t} + a\,f^M(0,t) + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right)$$

The initial curve is a Nelson-Siegel-Svensson curve, whose forward rate and its derivative are in closed form. Two sources, chosen with `HW_SOURCE` in `config.py`:

- **ECB AAA euro area curve (default, public data)**: the Svensson parameters published every business day by the ECB, stored in `data/ecb/`. The date is set by `HW_ECB_DATE`.
- **€STR OIS curve (Bloomberg data, not versioned)**: the €STR curve of 2 October 2026, bootstrapped and calibrated in the previous project.

## Maximum likelihood estimation

A single curve says nothing about a and σ, since θ(t) makes Hull-White reproduce it whatever their values. Their information lies in the **dynamics**: how much the curve moves from one day to the next (σ), and how a move of the short end spreads to the long end (a).

### The model under the historical measure

θ(t) is defined under the risk-neutral measure Q, where bonds are priced, but the curves are observed under the historical measure P. With a constant market price of risk λ, Girsanov's theorem shifts the drift by λσ:

$$dr_t = \big(\theta(t) + \lambda\sigma - a\,r_t\big)\,dt + \sigma\,dW^P_t$$

### One day of data

The model is **recalibrated every day on the previous day's curve**: θ(t) comes from yesterday's NSS curve, and the model is asked to explain today's curve. Over a step Δt:

- **The short rate** is Gaussian, with a mean and a variance in closed form, as for Vasicek.
- **The zero-coupon yields** are affine in the short rate: $y(\tau) = A_\tau + B_\tau\,r$, with $B_\tau = \frac{1 - e^{-a\tau}}{a\tau}$ and $A_\tau$ set by yesterday's curve. Today's τ-year yield is yesterday's forward rate for the same period, plus $B_\tau$ times the surprise on the short rate (plus a small σ² term).

With n tenors, one short rate cannot explain n yields exactly. The model adds **n − 1 errors**, Gaussian with a covariance matrix Σ: each day, the n yields are a linear transformation of (r, ε), which gives both the short rate implied by the whole curve and the errors. The likelihood of a day is the transition density of the short rate times the density of the errors, times the Jacobian of this change of variables.

### Likelihood and optimisation

- **Profile likelihood.** For given (a, σ, λ), the maximum likelihood estimate of Σ is the empirical covariance of the errors, $\hat\Sigma = \varepsilon^\top\varepsilon / (K - 1)$ over the K − 1 days. Plugging it back leaves a function of three parameters only.
- **Optimiser.** Nelder-Mead on (log a, log σ, λ), which keeps a and σ positive without bounds.
- **Confidence intervals.** Wald intervals from the Hessian of the log-likelihood at the estimates (central finite differences). As in the paper, they are the projections of the **joint** 95% region of the three parameters: the multiplier is $\sqrt{\chi^2_3(0.95)} \approx 2.80$ standard errors instead of 1.96.

### Six tenors, not eleven

The paper uses 13 tenors, from 1 month to 30 years. Here, the yields are taken from the ECB Svensson curves, which have **six parameters**: the yields of a same day are set by six numbers and cannot move independently, so with 11 tenors the 10 errors are almost collinear. Their covariance matrix is then nearly singular: the log-likelihood becomes numerically noisy, and Nelder-Mead never converged. With **6 tenors (3 months, 1, 2, 5, 10 and 15 years)**, the optimiser converges. This was found by debugging an estimation that never stopped.

`run_diagnostics` measures it, at the estimates obtained with the 6 tenors, against the 11 tenors 0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 10 and 15 years:

| Tenors | Condition number of Σ̂ | Smallest direction |
|---|---|---|
| 6 | 9.7·10² | 1.5·10⁻¹ bp |
| 11 | 6.9·10¹¹ | 7.0·10⁻⁶ bp |

The condition number is the ratio of the largest to the smallest eigenvalue of Σ̂, and the smallest direction the standard deviation of the errors along the eigenvector of the smallest eigenvalue. With the 11 tenors, there is a combination of the errors that almost never moves: the log-determinant of Σ̂ in the likelihood depends on an eigenvalue of the order of the rounding errors.

### Validation on simulated data

Before reading the estimates on market data, the estimator is checked on data where the true parameters are known. 20 histories of yields are simulated **exactly from the model** (a = 0.1, σ = 0.5%, λ = 0.3, errors of 2 bp), on the same dates and from the same previous-day ECB curves as the real data, then estimated like the market data.

## Results

### Estimation on the ECB curves

510 daily ECB AAA curves, from 9 December 2024 to 9 December 2026, 6 tenors (3 months to 15 years):

| Parameter | Estimate | Standard error | 95% joint interval |
|---|---|---|---|
| a | 0.140 | 0.017 | [0.093, 0.187] |
| σ | 0.463% | 0.015% | [0.422%, 0.503%] |
| λ | 0.04 | 0.70 | [−1.93, 2.01] |

- **a and σ are well identified.** The log-likelihood is clearly peaked in both (figure above).
- **λ is not.** Its interval contains 0 and spans about four units, as in the paper.
- The profiles are slices of the log-likelihood (one parameter varies, the two others stay at their estimates), close to parabolas, which supports Wald intervals here. Their red line at −1.92 is the one-parameter 95% threshold: the intervals it gives, about [0.11, 0.175] for a, [0.44%, 0.49%] for σ and [−1.35, 1.45] for λ, are narrower than the joint intervals of the table.

![Hull-White postcalibration errors](results/estimation/errors.png)

The errors, the part of today's curve that the model does not explain from yesterday's, have a standard deviation of **1.2 to 3.1 bp** depending on the tenor: about 2.5 bp at 3 months, 1.2 bp at 1 year, 2.1 bp at 2 years, 2.8 bp at 5 years and 3.1 bp at 10 years. They stay within about ±10 bp, except in early March 2025, when they reach about 20 bp at 5 and 10 years.

Compared with the daily changes of the yields, the error of a model that would predict "tomorrow = today", `run_diagnostics` gives:

| Tenor | Error std | Daily change std | Ratio |
|---|---|---|---|
| 3 months | 2.50 bp | 2.58 bp | 0.97 |
| 1 year | 1.25 bp | 3.00 bp | 0.42 |
| 2 years | 2.08 bp | 3.87 bp | 0.54 |
| 5 years | 2.76 bp | 4.00 bp | 0.69 |
| 10 years | 3.06 bp | 3.68 bp | 0.83 |

The model explains most between 1 and 5 years, and almost nothing at 3 months.

![Inferred short rate](results/estimation/short_rate.png)

- **The inferred short rate is not a market rate.** It is the short rate that best explains the whole curve. It is up to about 25 bp above the 3-month yield in December 2024 and January 2025, follows it closely from April 2025 to February 2026, drops about 35 bp below it in March 2026, and then stays about 15 to 20 bp below it until December 2026.
- **The standardized residuals of the short rate** have a mean of 0 and a standard deviation of 1, as they should, but their histogram is more peaked than a Gaussian, with heavier tails and one residual at about −6.7.

### Residual diagnostics

Under the model, the standardized residuals of the short rate and the postcalibration errors are Gaussian and have no autocorrelation. `run_diagnostics` tests both (Ljung-Box over 10 lags):

| Series | Skewness | Excess kurtosis | Jarque-Bera p-value | Autocorrelation (lag 1) | Ljung-Box p-value |
|---|---|---|---|---|---|
| Short rate | −0.49 | 5.31 | 1·10⁻¹³⁴ | −0.10 | 0.12 |
| Error 3 months | −0.32 | 1.55 | 1·10⁻¹³ | −0.13 | 0.047 |
| Error 1 year | 0.41 | 2.56 | 4·10⁻³⁴ | −0.12 | 0.054 |
| Error 2 years | 0.22 | 2.12 | 3·10⁻²² | −0.14 | 0.011 |
| Error 5 years | 0.60 | 4.96 | 6·10⁻¹²¹ | −0.06 | 0.26 |
| Error 10 years | 0.44 | 2.93 | 7·10⁻⁴⁴ | −0.03 | 0.52 |

- **Normality is rejected for every series.** The problem is the tails, not the asymmetry: the excess kurtosis ranges from 1.5 to 5.3, the skewness stays between −0.5 and 0.6.
- **The autocorrelation is small**: slightly negative at lag 1 for every series (−0.03 to −0.14). The Ljung-Box test does not reject the absence of autocorrelation at 5% for the short rate and the 1, 5 and 10-year errors, and rejects it for the 3-month and 2-year errors.
- With heavy tails, the Gaussian likelihood is a quasi-likelihood: the confidence intervals from the Hessian may be too narrow.

### The estimator recovers the true parameters

![Validation on simulated data](results/estimation/validation.png)

| Parameter | True value | Mean of 20 estimates | Standard deviation |
|---|---|---|---|
| a | 0.1 | 0.102 | 0.0055 |
| σ | 0.50% | 0.500% | 0.011% |
| λ | 0.3 | 0.25 | 0.57 |

- **No visible bias**: for each parameter, the gap between the mean of the estimates and the true value is small compared with the dispersion of the estimates. The 20 estimates of a range from about 0.095 to 0.113, those of σ from about 0.48% to 0.53%, and those of λ from about −1 to 1.3.
- **The precision matches the real data**: the dispersion of λ over the simulations (0.57) is of the same order as its standard error on the market data (0.70).
- The standard error of a on the market data (0.017) is larger than its dispersion on simulated data (0.0055).

### Comparison with the paper

The paper estimates the model on Euribor and swap rates from September 2017 to August 2019 (13 tenors, bootstrapped with natural cubic splines) and finds a = 0.050 [0.015, 0.093], σ = 0.107% [0.098, 0.117] and λ = −0.28 [−2.14, 1.53]. The estimates here differ, but so do the data: government AAA curves instead of interbank rates, six Svensson parameters instead of splines, 6 tenors instead of 13, and 2024-2026 instead of 2017-2019. What both estimations share is the poorly identified λ.

### Hull-White fits the initial curve

The fit is checked by Monte Carlo on the ECB curve of 9 December 2026 (10,000 paths, 50 steps per year). The gap to the NSS curve is averaged over **50 seeds** and compared to the **discretisation bias**, measured with σ = 0, where the model is deterministic and the whole gap comes from the Euler scheme.

![Hull-White noise vs bias](results/hull_white/zero_coupon_seeds_ecb.png)

- **The Monte Carlo has a small systematic bias**, peaking at about +1.2 bp around 3 years, which follows the discretisation bias at every maturity.
- **Once the discretisation bias is removed, no bias is left**: the corrected gap stays between −0.13 and +0.16 bp, within its ±2 standard errors band of the mean (about ±0.46 bp).
- **The discretisation bias is first order**: it is halved each time the time step is halved.

The fit for a single seed and for nine (a, σ) pairs, and the same checks on the €STR curve, are in [docs/theory.md](docs/theory.md).

## Conventions

- **Rates** are continuously compounded and in decimal (0.03 = 3%).
- **Time** is in years: the maturity from the curve date on the ECB curve, an ACT/360 year fraction from the settlement date on the €STR curve.
- **Estimation time step**: two consecutive ECB curves are one business day apart, and Δt = 1/252 year whatever the calendar gap. a and σ are therefore expressed per year of 252 business days.
- **Initial short rate**: $r_0 = f(0,0)$. On the ECB curve, it is an extrapolation of the curve to t = 0, not an observed rate.

The other conventions (units of the data files, ECB parameters, Monte Carlo) are in [docs/theory.md](docs/theory.md).

## Project structure

```
├── config.py                 # all the parameters (Vasicek V_, Hull-White HW_, estimation MLE_)
├── main.py                   # runs the parts selected by the RUN_ flags of config.py
├── data/
│   ├── ecb/                  # daily Svensson parameters of the ECB AAA curve
│   └── ois_parameters_all.csv   # NSS parameters from the NSS project (not versioned)
├── docs/
│   └── theory.md             # derivations and details of the simulation part
├── results/                  # figures: vasicek/, hull_white/, estimation/
├── src/
│   ├── curves/               # NSS formulas, loading of the parameters, history of yields
│   ├── utils/                # Monte Carlo pricer, figures
│   ├── vasicek/              # simulation, closed forms and figures
│   ├── hull_white/           # theta(t), simulation and figures
│   └── estimation/
│       ├── estimation.py     # likelihood, inferred history, optimisation, confidence intervals
│       ├── estimation_plots.py
│       ├── validation.py     # estimation on simulated histories
│       ├── diagnostics.py    # conditioning of the error covariance
│       └── run_*.py          # one runner per part
└── tests/                    # pytest
```

Each folder separates the computation from the figures; what the models share is in `utils/`.

## Usage

Requirements: Python 3.10+, numpy, pandas, scipy, statsmodels, matplotlib, and pytest for the tests.

```bash
python main.py   # the parts selected in config.py, figures saved in results/
pytest           # 62 tests
```

`main.py` runs the parts switched on by `RUN_VASICEK`, `RUN_HULL_WHITE`, `RUN_ESTIMATION`, `RUN_VALIDATION` and `RUN_DIAGNOSTICS` in `config.py`. The Hull-White figures take about one minute and the validation about one to two minutes; the other parts a few seconds each. `SHOW_FIGURES` chooses whether the figures are displayed or only saved. With the estimation, the validation and the diagnostics switched on (the default), the output is:

```
=== Maximum likelihood estimation of Hull-White ===
ECB AAA curves from 2024-12-09 to 2026-12-09 (510 days), tenors 0.25, 1, 2, 5, 10, 15 years

Parameter     Estimate   Std error   95% joint interval
a               0.1401      0.0168   [0.0931, 0.1871]
vol             0.463%      0.015%   [0.422%, 0.503%]
risk_price      0.0418      0.7036   [-1.9252, 2.0088]
Log-likelihood: 27285.7
Figures saved in results/estimation/

=== Validation on 20 simulated histories (about 1-2 min) ===
Yields simulated from the model with the true parameters of config.py, then estimated like the market data

Parameter     True value        Mean         Std
a                 0.1000      0.1019      0.0055
vol               0.500%      0.500%      0.011%
risk_price        0.3000      0.2524      0.5670
Figure saved in results/estimation/

=== Conditioning of the error covariance ===
At the estimates obtained with 6 tenors. A large condition number means a nearly singular covariance

Tenors    Condition number    Smallest direction
6                  9.7e+02            1.5e-01 bp
11                 6.9e+11            7.0e-06 bp

=== Errors vs daily changes of the yields ===
A ratio below 1 means the model explains part of the daily moves, compared with 'tomorrow = today'

Tenor      Error std    Daily change std     Ratio
0.25         2.50 bp             2.58 bp      0.97
1            1.25 bp             3.00 bp      0.42
2            2.08 bp             3.87 bp      0.54
5            2.76 bp             4.00 bp      0.69
10           3.06 bp             3.68 bp      0.83

=== Residual diagnostics ===
Under the model, each series is Gaussian and has no autocorrelation (Ljung-Box over 10 lags)

Series        Skewness  Excess kurtosis  JB p-value  Autocorr(1)  LB p-value
Short rate       -0.49             5.31    1.0e-134        -0.10     1.2e-01
Error 0.25       -0.32             1.55     1.0e-13        -0.13     4.7e-02
Error 1           0.41             2.56     4.3e-34        -0.12     5.4e-02
Error 2           0.22             2.12     2.5e-22        -0.14     1.1e-02
Error 5           0.60             4.96    6.4e-121        -0.06     2.6e-01
Error 10          0.44             2.93     7.1e-44        -0.03     5.2e-01
```

The repository runs as is on the ECB curve. To use the €STR OIS curve, copy the parameters file produced by the NSS project (`results/ois/ois_parameters_all.csv`) into `data/` and set `HW_SOURCE = "ois"` in `config.py`. Without this file, the 3 tests of the OIS loader are skipped.

The tests check the formulas against closed forms, finite differences or numerical integration, the Monte Carlo pricer and the Euler scheme, the building blocks of the likelihood, the recovery of known parameters on simulated data, the Hessian and the confidence intervals, and the diagnostics on errors with a known covariance and on series with known tails and autocorrelation.

## References

- Kladívko, K. and Rusý, T. (2023), *Maximum likelihood estimation of the Hull–White model*, Journal of Empirical Finance 70, 227-247. [doi:10.1016/j.jempfin.2022.12.002](https://doi.org/10.1016/j.jempfin.2022.12.002)
- European Central Bank, *Euro area yield curves*, daily Svensson parameters of the AAA curve (series `YC.B.U2.EUR.4F.G_N_A.SV_C_YM`). [ECB Data Portal](https://data.ecb.europa.eu/data/datasets/YC)
- Tuckman, B. and Serrat, A., *Fixed Income Securities*, chapters 7 to 9.
- Hull, J. C., *Options, Futures, and Other Derivatives*, Pearson, chapters on interest rate models.
