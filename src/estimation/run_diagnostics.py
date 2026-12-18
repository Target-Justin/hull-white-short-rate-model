import numpy as np

from config import (HW_ECB_DIR, HW_ECB_FILES,
                    MLE_TENORS, MLE_TENORS_FULL, MLE_START, MLE_END, MLE_DT,
                    MLE_A0, MLE_VOL0, MLE_RISK_PRICE0, MLE_OPTIONS)
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.diagnostics import compute_error_diagnostics
from src.estimation.estimation import estimate_parameters


def run_diagnostics() -> None:
    """Condition number of the error covariance for MLE_TENORS and MLE_TENORS_FULL, at the estimates obtained with MLE_TENORS."""

    print("\n=== Conditioning of the error covariance ===")
    print(f"At the estimates obtained with {len(MLE_TENORS)} tenors. A large condition number means a nearly singular covariance\n")

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=np.array(MLE_TENORS),
                                                            start=MLE_START, end=MLE_END)
    estimates, _ = estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters,
                                       tenors=np.array(MLE_TENORS), dt=MLE_DT,
                                       initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)

    print(f"{'Tenors':<8}{'Condition number':>18}{'Smallest direction':>22}")

    for tenors in (MLE_TENORS, MLE_TENORS_FULL):
        tenors = np.array(tenors)
        market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=tenors,
                                                                start=MLE_START, end=MLE_END)
        condition_number, smallest_std = compute_error_diagnostics(estimates=estimates, market_yields=market_yields,
                                                                   curve_parameters=curve_parameters, tenors=tenors, dt=MLE_DT)
        print(f"{len(tenors):<8}{condition_number:>18.1e}{smallest_std * 1e4:>19.1e} bp")