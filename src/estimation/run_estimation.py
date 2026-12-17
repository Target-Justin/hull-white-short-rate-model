import numpy as np

from config import (HW_ECB_DIR, HW_ECB_FILES,
                    MLE_TENORS, MLE_START, MLE_END, MLE_DT,
                    MLE_A0, MLE_VOL0, MLE_RISK_PRICE0, MLE_OPTIONS,
                    MLE_HESSIAN_STEPS, MLE_CONFIDENCE)
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.estimation import estimate_parameters, compute_confidence_intervals
from src.estimation.estimation_plots import plot_estimation


def run_estimation() -> None:
    """
    Run the maximum likelihood estimation of the Hull-White model on the ECB AAA curve
    history and print the estimates of a, vol and the market price of risk.
    """

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=MLE_TENORS,
                                                            start=MLE_START, end=MLE_END)
    estimates, log_likelihood = estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters, 
                                                    tenors=np.array(MLE_TENORS), dt=MLE_DT,
                                                    initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)
    a, vol, risk_price = estimates
    print(f"a = {a:.4f}   vol = {vol:.3%}   risk price = {risk_price:.3f}   log-likelihood = {log_likelihood:.1f}")
    plot_estimation(estimates=estimates, market_yields=market_yields, curve_parameters=curve_parameters)
    std_errors, lower_bound, upper_bound = compute_confidence_intervals(estimates=estimates, market_yields=market_yields,
                                                                         curve_parameters=curve_parameters, tenors=np.array(MLE_TENORS),
                                                                         dt=MLE_DT, steps=MLE_HESSIAN_STEPS, confidence=MLE_CONFIDENCE)
    for name, estimate, standard_error, low, high in zip(["a", "vol", "risk_price"], estimates, std_errors, lower_bound, upper_bound):
        print(f"{name:<12} {estimate:.4f}   se {standard_error:.4f}   [{low:.4f}, {high:.4f}]")