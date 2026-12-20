import numpy as np

from config import (HW_ECB_DIR, HW_ECB_FILES,
                    MLE_TENORS, MLE_TENORS_FULL, MLE_START, MLE_END, MLE_DT,
                    MLE_A0, MLE_VOL0, MLE_RISK_PRICE0, MLE_OPTIONS, MLE_LJUNG_BOX_LAGS)
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.diagnostics import compute_error_diagnostics, compare_errors_to_daily_changes, compute_residual_statistics
from src.estimation.estimation import estimate_parameters, infer_history, compute_standardized_residuals


def run_diagnostics() -> None:
    """
    Condition number of the error covariance for MLE_TENORS and MLE_TENORS_FULL, at the estimates obtained with MLE_TENORS,
    and standard deviation of the errors compared with that of the daily changes of the yields.
    """

    print("\n=== Conditioning of the error covariance ===")
    print(f"At the estimates obtained with {len(MLE_TENORS)} tenors. A large condition number means a nearly singular covariance\n")

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=np.array(MLE_TENORS),
                                                            start=MLE_START, end=MLE_END)
    estimates, _ = estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters,
                                       tenors=np.array(MLE_TENORS), dt=MLE_DT,
                                       initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)

    history, errors = infer_history(estimates=estimates, market_yields=market_yields, curve_parameters=curve_parameters,
                              tenors=np.array(MLE_TENORS), dt=MLE_DT)
    error_ratio = compare_errors_to_daily_changes(errors=errors, market_yields=market_yields)

    print(f"{'Tenors':<8}{'Condition number':>18}{'Smallest direction':>22}")

    for tenors in (MLE_TENORS, MLE_TENORS_FULL):
        tenors = np.array(tenors)
        market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=tenors,
                                                                start=MLE_START, end=MLE_END)
        condition_number, smallest_std = compute_error_diagnostics(estimates=estimates, market_yields=market_yields,
                                                                   curve_parameters=curve_parameters, tenors=tenors, dt=MLE_DT)
        print(f"{len(tenors):<8}{condition_number:>18.1e}{smallest_std * 1e4:>19.1e} bp")

    print("\n=== Errors vs daily changes of the yields ===")
    print("A ratio below 1 means the model explains part of the daily moves, compared with 'tomorrow = today'\n")
    print(f"{'Tenor':<8}{'Error std':>12}{'Daily change std':>20}{'Ratio':>10}")

    for tenor, row in error_ratio.iterrows():
        print(f"{tenor:<8g}{row['error_std'] * 1e4:>9.2f} bp{row['change_std'] * 1e4:>17.2f} bp{row['ratio']:>10.2f}")

    residuals = compute_standardized_residuals(history=history)
    series = {"Short rate": residuals} | {f"Error {tenor:g}": errors[tenor] for tenor in errors.columns}

    print("\n=== Residual diagnostics ===")
    print(f"Under the model, each series is Gaussian and has no autocorrelation (Ljung-Box over {MLE_LJUNG_BOX_LAGS} lags)\n")
    print(f"{'Series':<12}{'Skewness':>10}{'Excess kurtosis':>17}{'JB p-value':>12}{'Autocorr(1)':>13}{'LB p-value':>12}")
    for name, values in series.items():
        stats = compute_residual_statistics(series=values, lags=MLE_LJUNG_BOX_LAGS)
        print(f"{name:<12}{stats['skewness']:>10.2f}{stats['excess_kurtosis']:>17.2f}{stats['jarque_bera_pvalue']:>12.1e}"
              f"{stats['autocorrelation']:>13.2f}{stats['ljung_box_pvalue']:>12.1e}")