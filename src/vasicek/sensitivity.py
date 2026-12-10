import matplotlib.pyplot as plt

from config import V_R0, V_B, V_A, V_VOL, V_T, V_N_STEPS, V_N_PATHS, V_SEED, V_N_PLOTS, V_RESULTS_DIR
from src.utils.plots import plot_path
from src.vasicek.vasicek import simulate_vasicek


PARAM_DESCRIPTIONS = {"r0": "the initial short rate r0", "b": "the long-term mean b",
                      "a": "the mean-reversion speed a", "vol": "the volatility σ"}

PARAM_FORMATS = {"r0": lambda x: f"r0 = {x:.1%}", "b": lambda x: f"b = {x:.1%}",
                 "a": lambda x: f"a = {x}", "vol": lambda x: f"σ = {x:.1%}"}


def plot_parameter_sensitivity(param_name: str, param_values: list) -> None:
    """
    Plot the sensitivity of the Vasicek short rate to one parameter.

    Simulates the model once per value in param_values, all other parameters
    being set to their base values from config.py, and draws one subplot per
    value on a shared y-axis. The same seed is used for every simulation, so
    differences between subplots only come from the parameter.

    Args:
        param_name: Name of the varying parameter, matching an argument of
            simulate_vasicek ("r0", "b", "a" or "vol").
        param_values: Values taken by the varying parameter.
    """

    general_params = {"r0": V_R0, "b": V_B, "a": V_A, "vol": V_VOL,
              "T": V_T, "n_steps": V_N_STEPS, "n_paths": V_N_PATHS, "seed": V_SEED}

    fig, axes = plt.subplots(1, len(param_values), figsize=(15, 4.5), sharey=True, constrained_layout=True)

    for ax, value in zip(axes, param_values):
        params = general_params.copy()
        params[param_name] = value
        r = simulate_vasicek(**params)
        plot_path(r=r, T=params["T"], reference=params["b"], reference_label="b", n_plot=V_N_PLOTS, ax=ax, title=PARAM_FORMATS[param_name](value))
    axes[0].set_ylabel("Short rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fixed_params = ", ".join(PARAM_FORMATS[name](general_params[name]) for name in PARAM_FORMATS if name != param_name)
    fig.suptitle(f"Vasicek short rate: effect of {PARAM_DESCRIPTIONS[param_name]} ({fixed_params})")
    V_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(V_RESULTS_DIR / f"sensitivity_{param_name}.png", dpi=150, bbox_inches="tight")
    plt.show()