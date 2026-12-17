import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter

from config import MLE_TENORS, MLE_DT, MLE_RESULTS_DIR
from src.estimation.estimation import (compute_b_tau, compute_a_tau, compute_short_rate_moments, compute_h_matrix,
                                       infer_short_rate, compute_log_likelihood)
from src.utils.plots import finish_figure


CHI2_95 = 1.92                        # Half the 95% chi-square quantile (1 dof): likelihood drop of a 95% interval


def infer_history(estimates: np.ndarray, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Short rate, its conditional mean and variance, and postcalibration errors of every day, at the estimates.
    Returns (history, errors), both indexed by date (the first date is only used as the previous day).
    """

    a, vol, risk_price = estimates
    yields_array = market_yields.to_numpy()
    parameters_array = curve_parameters.to_numpy()
    h_matrix = compute_h_matrix(b_tau=compute_b_tau(a=a, tenors=tenors))

    rows, errors = [], []
    for k in range(1, len(market_yields)):
        parameters = tuple(parameters_array[k - 1])
        a_tau = compute_a_tau(parameters=parameters, a=a, vol=vol, tenors=tenors, dt=dt)
        r, epsilon = infer_short_rate(yields=yields_array[k], a_tau=a_tau, h_matrix=h_matrix)
        mean, variance = compute_short_rate_moments(parameters=parameters, a=a, vol=vol, risk_price=risk_price, dt=dt)
        rows.append((r, mean, variance))
        errors.append(epsilon)

    dates = market_yields.index[1:]
    history = pd.DataFrame(rows, index=dates, columns=["short_rate", "mean", "variance"])
    return history, pd.DataFrame(errors, index=dates, columns=list(tenors[:-1]))


def plot_short_rate(history: pd.DataFrame, market_yields: pd.DataFrame) -> None:
    """Inferred short rate against the shortest market yield, and its standardized residuals."""

    residuals = (history["short_rate"] - history["mean"]) / np.sqrt(history["variance"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    ax = axes[0]
    ax.plot(history.index, history["short_rate"], color="tab:blue", linewidth=1.2, label="Inferred short rate")
    ax.plot(history.index, market_yields[market_yields.columns[0]].iloc[1:], color="black", linestyle="--", linewidth=1,
            label=f"Market {market_yields.columns[0]}-year yield")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_title("Short rate inferred from the whole curve")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.hist(residuals, bins=40, density=True, color="tab:blue", alpha=0.6, label="Standardized residuals")
    x = np.linspace(-4, 4, 200)
    ax.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), color="black", linewidth=1, label="N(0, 1)")
    ax.set_title(f"Short rate residuals (mean {residuals.mean():.2f}, std {residuals.std():.2f})")
    ax.legend(frameon=False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    axes[0].tick_params(axis="x", rotation=30)
    fig.suptitle("Hull-White short rate at the maximum likelihood estimates")
    finish_figure(fig, MLE_RESULTS_DIR / "short_rate.png")


def plot_errors(errors: pd.DataFrame) -> None:
    """Postcalibration errors over time and their standard deviation by tenor, in bp."""

    errors_bp = errors * 1e4

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    ax = axes[0]
    for tenor in errors_bp.columns:
        ax.plot(errors_bp.index, errors_bp[tenor], linewidth=0.8, alpha=0.8, label=f"{tenor}-year")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Error (bp)")
    ax.set_title("Market minus model, the day after calibration")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, ncol=2)

    ax = axes[1]
    ax.bar([str(tenor) for tenor in errors_bp.columns], errors_bp.std(), color="tab:blue", alpha=0.8)
    ax.set_xlabel("Tenor (years)")
    ax.set_ylabel("Standard deviation (bp)")
    ax.set_title("Size of the errors by tenor")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    fig.suptitle("Hull-White postcalibration errors")
    finish_figure(fig, MLE_RESULTS_DIR / "errors.png")


def plot_likelihood_profile(estimates: np.ndarray, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float, n_points: int = 21) -> None:
    """
    Log-likelihood when one parameter moves and the others stay at their estimates.
    The parameter is well identified where the curve falls below -1.92 quickly.
    """

    a, vol, risk_price = estimates
    max_log_likelihood = compute_log_likelihood(a=a, vol=vol, risk_price=risk_price, market_yields=market_yields,
                                                curve_parameters=curve_parameters, tenors=tenors, dt=dt)
    grids = {"a": np.linspace(0.5 * a, 1.5 * a, n_points),
             "vol": np.linspace(0.8 * vol, 1.2 * vol, n_points),
             "risk_price": np.linspace(risk_price - 3, risk_price + 3, n_points)}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, (name, grid) in zip(axes, grids.items()):
        values = []
        for value in grid:
            parameters = {"a": a, "vol": vol, "risk_price": risk_price, name: value}
            values.append(compute_log_likelihood(**parameters, market_yields=market_yields, curve_parameters=curve_parameters,
                                                 tenors=tenors, dt=dt) - max_log_likelihood)
        ax.plot(grid, values, color="tab:blue", linewidth=1.5)
        ax.axhline(-CHI2_95, color="tab:red", linestyle="--", linewidth=1, label="95% interval")
        ax.axvline(dict(a=a, vol=vol, risk_price=risk_price)[name], color="black", linewidth=1, label="Estimate")
        ax.set_xlabel(name)
        ax.set_title(f"Profile in {name}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Log-likelihood minus maximum")
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    axes[0].legend(frameon=False)
    fig.suptitle(f"Log-likelihood profiles (a = {a:.3f}, σ = {vol:.2%}, λ = {risk_price:.2f})")
    finish_figure(fig, MLE_RESULTS_DIR / "likelihood_profile.png")


def plot_estimation(estimates: np.ndarray, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame) -> None:
    """All the estimation figures, saved in MLE_RESULTS_DIR."""

    tenors = np.array(MLE_TENORS)
    history, errors = infer_history(estimates=estimates, market_yields=market_yields, curve_parameters=curve_parameters,
                                    tenors=tenors, dt=MLE_DT)
    plot_short_rate(history=history, market_yields=market_yields)
    plot_errors(errors=errors)
    plot_likelihood_profile(estimates=estimates, market_yields=market_yields, curve_parameters=curve_parameters,
                            tenors=tenors, dt=MLE_DT)
