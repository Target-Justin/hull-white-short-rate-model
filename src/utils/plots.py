import matplotlib.pyplot as plt
import numpy as np

from config import SHOW_FIGURES
from matplotlib.ticker import PercentFormatter


def plot_path(r: np.ndarray, T: float, n_plot: int, ax: plt.Axes, title: str, reference: float | np.ndarray | None = None, reference_label: str | None = None) -> None:
    """
    Plot a few short rate paths, the empirical mean and the 5%-95% band on ax.
    reference: optional level, a scalar (Vasicek b) or a curve over time (Hull-White f(0, t)).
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


def finish_figure(fig: plt.Figure, path) -> None:
    """Save the figure, then show it if SHOW_FIGURES is True, otherwise close it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)