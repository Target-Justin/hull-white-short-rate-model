import numpy as np

from config import (HW_ECB_DIR, HW_ECB_FILES,
                    MLE_TENORS, MLE_START, MLE_END, MLE_DT,
                    MLE_A0, MLE_VOL0, MLE_RISK_PRICE0, MLE_OPTIONS,
                    MLE_HESSIAN_STEPS, MLE_CONFIDENCE, MLE_RESULTS_DIR)
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.estimation import estimate_parameters, compute_confidence_intervals
from src.estimation.estimation_plots import plot_estimation


def run_estimation() -> None:
    """
    Run the maximum likelihood estimation of the Hull-White model on the ECB AAA curve history,
    print the estimates of a, vol and the market price of risk with their confidence intervals, and save the figures.
    """

    print("\n=== Maximum likelihood estimation of Hull-White ===")

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=MLE_TENORS,
                                                            start=MLE_START, end=MLE_END)

    print(f"ECB AAA curves from {market_yields.index[0]:%Y-%m-%d} to {market_yields.index[-1]:%Y-%m-%d} ({len(market_yields)} days), "
          f"tenors {', '.join(f'{tenor:g}' for tenor in MLE_TENORS)} years\n")

    estimates, log_likelihood = estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters,
                                                    tenors=np.array(MLE_TENORS), dt=MLE_DT,
                                                    initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)
    std_errors, lower_bound, upper_bound = compute_confidence_intervals(estimates=estimates, market_yields=market_yields,
                                                                         curve_parameters=curve_parameters, tenors=np.array(MLE_TENORS),
                                                                         dt=MLE_DT, steps=MLE_HESSIAN_STEPS, confidence=MLE_CONFIDENCE)

    print(f"{'Parameter':<12}{'Estimate':>10}{'Std error':>12}   {MLE_CONFIDENCE:.0%} joint interval")
    for name, fmt, estimate, standard_error, low, high in zip(["a", "vol", "risk_price"], [".4f", ".3%", ".4f"], estimates, std_errors, lower_bound, upper_bound):
        print(f"{name:<12}{estimate:>10{fmt}}{standard_error:>12{fmt}}   [{low:{fmt}}, {high:{fmt}}]")
    print(f"Log-likelihood: {log_likelihood:.1f}")

    plot_estimation(estimates=estimates, market_yields=market_yields, curve_parameters=curve_parameters)
    print(f"Figures saved in results/{MLE_RESULTS_DIR.name}/")