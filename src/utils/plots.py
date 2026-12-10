import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import PercentFormatter


def plot_path(r: np.ndarray, T: float, n_plot: int, ax: plt.Axes, title: str, reference: float | np.ndarray | None = None, reference_label: str | None = None) -> None:
    """
    Plot simulated short rate paths on a given axis.

    Draws a few sample paths, the empirical mean across all paths, the
    5%-95% empirical quantile band and, optionally, a reference level: a
    constant (the long-term mean b under Vasicek) or a curve over time (the
    initial forward curve f(0, t) under Hull-White).

    Args:
        r: Simulated paths, of shape (n_paths, n_steps + 1).
        T: Simulation horizon (in years), used to build the time axis.
        n_plot: Number of sample paths to display.
        ax: Matplotlib axis to draw on.
        title: Title of the subplot.
        reference: Optional reference level, either a scalar drawn as a
            horizontal line or an array of shape (n_steps + 1,) drawn
            against time. Nothing is drawn if None.
        reference_label: Legend label of the reference level.
    """

    n_steps = r.shape[1] - 1
    t = np.linspace(0, T, n_steps + 1)
    ax.fill_between(t, np.quantile(r, 0.05, axis=0), np.quantile(r, 0.95, axis=0), color="tab:blue", alpha=0.15, linewidth=0, label="5%-95% quantiles")
    ax.plot(t, r[:n_plot].T, color="tab:blue", linewidth=0.8, alpha=0.5)
    ax.plot(t, np.mean(r, axis=0), color="tab:red", linewidth=2, label="Empirical mean")
    if np.isscalar(reference):
        ax.axhline(reference, linestyle="--", color="black", linewidth=1, label=reference_label)
    elif reference is not None:
        ax.plot(t, reference, linestyle="--", color="black", linewidth=1, label=reference_label)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    ax.set_xlabel("Time (years)")
    ax.set_title(title)