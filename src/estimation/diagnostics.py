import numpy as np
import pandas as pd

from src.estimation.estimation import infer_history


def compute_covariance_diagnostics(errors: np.ndarray) -> tuple[float, float]:
    """Condition number of the error covariance and standard deviation of the errors in its smallest direction."""

    sigma_hat = errors.T @ errors / len(errors)
    condition_number = np.linalg.cond(sigma_hat)
    smallest_std = np.sqrt(np.linalg.eigvalsh(sigma_hat).min())

    return condition_number, smallest_std


def compute_error_diagnostics(estimates: np.ndarray, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float) -> tuple[float, float]:
    """Condition number and smallest direction of the error covariance at given parameters, for the tenors of market_yields."""

    _, errors = infer_history(estimates=estimates, market_yields=market_yields,
                              curve_parameters=curve_parameters, tenors=tenors, dt=dt)
    errors = errors.to_numpy()

    error_diagnostics = compute_covariance_diagnostics(errors=errors)
    return error_diagnostics


def compare_errors_to_daily_changes(errors: pd.DataFrame, market_yields: pd.DataFrame) -> pd.DataFrame:
    """Standard deviation of the errors and of the daily changes of the yields by tenor, and their ratio."""

    daily_changes = market_yields.diff().dropna()
    daily_changes = daily_changes[market_yields.columns[:-1]]

    error_std = errors.std()
    change_std = daily_changes.std()

    ratio = error_std / change_std

    return pd.DataFrame({"error_std": error_std, "change_std": change_std, "ratio": ratio})
