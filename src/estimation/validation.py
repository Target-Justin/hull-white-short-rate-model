import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter

from config import MLE_RESULTS_DIR
from src.curves.nss_curve import compute_zero_coupon_rate
from src.estimation.estimation import compute_b_tau, compute_a_tau, compute_short_rate_moments, compute_h_matrix, estimate_parameters
from src.utils.plots import finish_figure

def simulate_market_yields(curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float, a: float, vol: float, risk_price: float, error_std: float, seed: int) -> pd.DataFrame:
    """
    Market yields following the Hull-White model exactly, each day built from the previous day's NSS curve.
    The first date only serves as the previous day and gets its NSS curve.
    """

    n = len(tenors)
    n_dates = len(curve_parameters)
    parameters_array = curve_parameters.to_numpy()

    b_tau = compute_b_tau(a=a, tenors=tenors)
    h_matrix = compute_h_matrix(b_tau=b_tau)

    rng = np.random.default_rng(seed=seed)
    yields = [compute_zero_coupon_rate(*parameters_array[0], t=tenors)]

    for k in range(1, n_dates):
        parameters = tuple(parameters_array[k-1])
        mean, variance = compute_short_rate_moments(parameters=parameters, a=a, vol=vol, risk_price=risk_price, dt=dt)

        r = rng.normal(mean, np.sqrt(variance))
        errors = rng.normal(0, error_std, n-1)

        a_tau = compute_a_tau(parameters=parameters, a=a, vol=vol, tenors=tenors, dt=dt)
        yield_today = a_tau + h_matrix @ np.r_[r, errors]
        yields.append(yield_today)

    return pd.DataFrame(yields, index=curve_parameters.index, columns=list(tenors))


def estimate_on_simulations(curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float, a: float, vol: float, risk_price: float, error_std: float, seeds: list[int], initial_guess: tuple[float, float, float], options: dict) -> np.ndarray:
    """Estimates of (a, vol, risk_price) on yields simulated with each seed, one row per seed."""

    estimates = []

    for seed in seeds:
        simulated_yields = simulate_market_yields(curve_parameters=curve_parameters, tenors=tenors,
                                        dt=dt, a=a, vol=vol, risk_price=risk_price,
                                        error_std=error_std, seed=seed)
        parameters, _ = estimate_parameters(market_yields=simulated_yields, curve_parameters=curve_parameters,
                                         tenors=tenors, dt=dt, initial_guess=initial_guess, options=options)
        estimates.append(parameters)

    return np.array(estimates)


def plot_validation(estimates: np.ndarray, true_values: tuple[float, float, float]) -> None:
    """Estimates on simulated yields against the true parameters, one histogram per parameter."""

    names = ["a", "vol", "risk_price"]
    n_seeds = len(estimates)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for i, (ax, name, true_value) in enumerate(zip(axes, names, true_values)):
        values = estimates[:, i]
        mean, std = values.mean(), values.std(ddof=1)

        ax.hist(values, bins=10, color="tab:blue", alpha=0.6)
        ax.axvline(true_value, color="black", linewidth=1.5, label="True value")
        ax.axvline(mean, color="tab:red", linestyle="--", linewidth=1.5, label="Mean of estimates")
        ax.set_xlabel(name)
        ax.set_title(f"{name}: {mean:.4g} ± {std:.2g} (true {true_value:.4g})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Number of simulations")
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    axes[0].legend(frameon=False)
    fig.suptitle(f"Maximum likelihood estimates on {n_seeds} simulated histories")
    finish_figure(fig, MLE_RESULTS_DIR / "validation.png")