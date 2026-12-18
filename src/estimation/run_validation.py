import numpy as np

from config import (HW_ECB_DIR, HW_ECB_FILES,
                    MLE_TENORS, MLE_START, MLE_END, MLE_DT,
                    MLE_A0, MLE_VOL0, MLE_RISK_PRICE0, MLE_OPTIONS,
                    MLE_SIM_A, MLE_SIM_VOL, MLE_SIM_RISK_PRICE,
                    MLE_SIM_ERROR_STD, MLE_SIM_SEED, MLE_SIM_N_SEEDS,
                    MLE_RESULTS_DIR)
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.validation import estimate_on_simulations, plot_validation


def run_validation() -> None:
    """
    Estimate the Hull-White model on MLE_SIM_N_SEEDS histories simulated with the true parameters of config.py,
    print the mean and standard deviation of the estimates and plot them against the true values.
    """

    print(f"\n=== Validation on {MLE_SIM_N_SEEDS} simulated histories (about 1-2 min) ===")
    print("Yields simulated from the model with the true parameters of config.py, then estimated like the market data\n")

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    _, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=np.array(MLE_TENORS), start=MLE_START, end=MLE_END)
    seeds = list(range(MLE_SIM_SEED, MLE_SIM_SEED + MLE_SIM_N_SEEDS))
    estimates = estimate_on_simulations(curve_parameters=curve_parameters, tenors=np.array(MLE_TENORS),
                                        dt=MLE_DT, a=MLE_SIM_A, vol=MLE_SIM_VOL, risk_price=MLE_SIM_RISK_PRICE,
                                        error_std=MLE_SIM_ERROR_STD, seeds=seeds,
                                        initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0),
                                        options=MLE_OPTIONS)

    true_values = (MLE_SIM_A, MLE_SIM_VOL, MLE_SIM_RISK_PRICE)
    print(f"{'Parameter':<12}{'True value':>12}{'Mean':>12}{'Std':>12}")
    for i, (name, fmt, true_value) in enumerate(zip(["a", "vol", "risk_price"], [".4f", ".3%", ".4f"], true_values)):
        print(f"{name:<12}{true_value:>12{fmt}}{estimates[:, i].mean():>12{fmt}}{estimates[:, i].std(ddof=1):>12{fmt}}")

    plot_validation(estimates=estimates, true_values=true_values)
    print(f"Figure saved in results/{MLE_RESULTS_DIR.name}/")