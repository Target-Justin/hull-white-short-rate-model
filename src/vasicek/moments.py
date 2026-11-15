import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import PercentFormatter

from config import R0, B, A, VOL, T, N_STEPS, N_PATHS, SEED, RESULTS_DIR
from src.vasicek.vasicek import simulate_vasicek, vasicek_moments


def plot_moments_check(n_se: float = 2) -> None:
    """
    Compare the empirical moments of the simulated Vasicek short rate with
    their closed-form values.

    Simulates the model with the base parameters from config.py, then draws
    the empirical mean and variance across paths at every date, against the
    closed-form curves surrounded by a band of n_se Monte Carlo standard
    errors. If the simulation is correct, the empirical curves stay inside
    the bands.

    Args:
        n_se: Width of the band, in Monte Carlo standard errors.
    """

    r = simulate_vasicek(r0=R0, a=A, b=B, vol=VOL, T=T, n_steps=N_STEPS, n_paths=N_PATHS, seed=SEED)
    t = np.linspace(0, T, N_STEPS + 1)
    mean_th, var_th = vasicek_moments(r0=R0, a=A, b=B, vol=VOL, t=t)
    mean_emp, var_emp = r.mean(axis=0), r.var(axis=0, ddof=1)
    se_mean, se_var = np.sqrt(var_th / N_PATHS), var_th * np.sqrt(2 / (N_PATHS - 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    # Variance in %² (1e-4 in decimal) to keep readable tick labels
    panels = [(axes[0], mean_emp, mean_th, se_mean, "Mean"),
              (axes[1], var_emp * 1e4, var_th * 1e4, se_var * 1e4, "Variance (%²)")]
    for ax, emp, th, se, name in panels:
        ax.fill_between(t, th - n_se * se, th + n_se * se, color="tab:blue", alpha=0.15, linewidth=0, label=f"Closed form ± {n_se} SE")
        ax.plot(t, th, color="black", linestyle="--", linewidth=1, label="Closed form")
        ax.plot(t, emp, color="tab:red", linewidth=1.5, label="Empirical")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Time (years)")
        ax.set_title(name)
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"Vasicek short rate: empirical vs closed-form moments "
                 f"(r0 = {R0:.1%}, b = {B:.1%}, a = {A}, σ = {VOL:.1%}, {N_PATHS} paths, Δt = {T / N_STEPS})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / f"moments_check.png", dpi=150, bbox_inches="tight")
    plt.show()