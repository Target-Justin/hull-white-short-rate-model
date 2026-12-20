import numpy as np
import pandas as pd
import warnings

from scipy.optimize import minimize
from scipy.stats import chi2
from typing import Callable

from src.curves.nss_curve import compute_forward, compute_zero_coupon_rate


def compute_b_tau(a: float, tenors: np.ndarray) -> np.ndarray:
    """Sensitivity of the tau-yield to the short rate: b(tau) = (1 - e^{-a tau}) / (a tau)."""
    return (1 - np.exp(-a * tenors)) / (a * tenors)


def compute_a_tau(parameters: tuple[float, float, float, float, float, float], a: float, vol: float, tenors: np.ndarray, dt: float) -> np.ndarray:
    """
    Constant term of the Hull-White yields, from the NSS curve of the previous day:
    a(tau) = f(dt, dt + tau) - b(tau) f(dt) + b(tau)^2 tau vol^2 / (4a) (1 - e^{-2a dt}).
    """

    b_tau = compute_b_tau(a=a, tenors=tenors)
    forward_dt = compute_forward(*parameters, t=dt)
    rate_dt = compute_zero_coupon_rate(*parameters, t=dt)
    rate_dt_tau = compute_zero_coupon_rate(*parameters, t=dt + tenors)
    forward = ((dt + tenors) * rate_dt_tau - dt * rate_dt) / tenors

    return forward - b_tau * forward_dt + b_tau**2 * tenors * vol**2 / (4*a) * (1 - np.exp(-2*a*dt))


def compute_short_rate_moments(parameters: tuple[float, float, float, float, float, float], a: float, vol: float, risk_price: float, dt: float) -> tuple[float, float]:
    """Mean and variance of today's short rate given yesterday's curve, under P."""

    forward_dt = compute_forward(*parameters, t=dt)

    mean = forward_dt + vol**2 / (2 * a**2) * (1 - np.exp(-a * dt))**2 + risk_price * vol / a * (1 - np.exp(-a * dt))
    variance = vol**2 / (2*a) * (1 - np.exp(-2 * a * dt))

    return mean, variance


def compute_h_matrix(b_tau: np.ndarray) -> np.ndarray:
    """
    Transformation matrix H = (b W): b_tau in the first column, then an identity for the
    first n - 1 tenors and a last row of 1 / sqrt(n - 1).
    """

    n = len(b_tau)
    h_matrix = np.zeros((n,n))

    h_matrix[:, 0] = b_tau
    h_matrix[:n-1, 1:] = np.eye(n - 1)
    h_matrix[n-1, 1:] = 1 / np.sqrt(n - 1)

    return h_matrix


def compute_b_tilde(b_tau: np.ndarray) -> float:
    """Determinant of H, used as the Jacobian in the likelihood: b(tau_n) - sum of the other b(tau) / sqrt(n - 1)."""

    n = len(b_tau)
    return b_tau[-1] - 1 / np.sqrt(n - 1) * np.sum(b_tau[:-1])


def infer_short_rate(yields: np.ndarray, a_tau: np.ndarray, h_matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """Short rate and postcalibration errors of one day, solving yields = a_tau + H (r, errors)."""

    sol = np.linalg.solve(h_matrix, yields - a_tau)
    return sol[0], sol[1:]


def compute_log_likelihood(a: float, vol: float, risk_price: float, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float) -> float:
    """
    Profile log-likelihood of the Hull-White parameters over the whole history (constants dropped):
    each day, the short rate and errors are inferred from yesterday's curve, and the error
    covariance is replaced by its estimate from the errors themselves.
    """

    yields_array = market_yields.to_numpy()
    parameters_array = curve_parameters.to_numpy()

    n_dates = len(market_yields)

    b_tau = compute_b_tau(a=a, tenors=tenors)
    h_matrix = compute_h_matrix(b_tau=b_tau)
    b_tilde = compute_b_tilde(b_tau=b_tau)

    log_likelihood = 0
    errors = []

    for k in range(1, n_dates):

        parameters = tuple(parameters_array[k - 1])
        yields_today = yields_array[k]
        a_tau = compute_a_tau(parameters=parameters, a=a, vol=vol, tenors=tenors, dt=dt)
        r, epsilon = infer_short_rate(yields=yields_today, a_tau=a_tau, h_matrix=h_matrix)
        mean, variance = compute_short_rate_moments(parameters=parameters, a=a, vol=vol, risk_price=risk_price, dt=dt)

        log_likelihood += -1/2 * np.log(variance) - (r - mean)**2 / (2*variance)
        errors.append(epsilon)

    errors = np.array(errors)
    sigma_hat = errors.T @ errors / (n_dates - 1)

    log_likelihood -= (n_dates-1) * np.log(abs(b_tilde)) + ((n_dates-1)/2) * np.linalg.slogdet(sigma_hat)[1]
    return log_likelihood


def infer_history(estimates: np.ndarray, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Short rate, its conditional mean and variance, and postcalibration errors of every day, at the estimates.
    Returns (history, errors), both indexed by date (the first date is only used as the previous day).
    """

    a, vol, risk_price = estimates
    yields_array = market_yields.to_numpy()
    parameters_array = curve_parameters.to_numpy()
    h_matrix = compute_h_matrix(b_tau=compute_b_tau(a=a, tenors=tenors))

    rows, errors = [], []
    for k in range(1, len(market_yields)):
        parameters = tuple(parameters_array[k - 1])
        a_tau = compute_a_tau(parameters=parameters, a=a, vol=vol, tenors=tenors, dt=dt)
        r, epsilon = infer_short_rate(yields=yields_array[k], a_tau=a_tau, h_matrix=h_matrix)
        mean, variance = compute_short_rate_moments(parameters=parameters, a=a, vol=vol, risk_price=risk_price, dt=dt)
        rows.append((r, mean, variance))
        errors.append(epsilon)

    dates = market_yields.index[1:]
    history = pd.DataFrame(rows, index=dates, columns=["short_rate", "mean", "variance"])
    return history, pd.DataFrame(errors, index=dates, columns=list(tenors[:-1]))


def compute_standardized_residuals(history: pd.DataFrame) -> pd.Series:
    """Short rate minus its conditional mean, divided by its conditional standard deviation."""

    return (history["short_rate"] - history["mean"]) / np.sqrt(history["variance"])


def estimate_parameters(market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float, initial_guess: tuple[float, float, float], options: dict) -> tuple[np.ndarray, float]:
    """
    Maximum likelihood estimates of (a, vol, risk_price) and the maximum log-likelihood.
    Nelder-Mead runs on (log a, log vol, risk_price), so a and vol stay positive without bounds.
    """

    def objective(x: np.ndarray) -> float:
        return -compute_log_likelihood(a=np.exp(x[0]), vol=np.exp(x[1]), risk_price=x[2], market_yields=market_yields,
                                        curve_parameters=curve_parameters, tenors=tenors, dt=dt)

    x0 = (np.log(initial_guess[0]), np.log(initial_guess[1]), initial_guess[2])

    res = minimize(objective, x0=x0, method="Nelder-Mead", options=options)

    if not res.success:
        warnings.warn(f"Nelder-Mead did not converge: {res.message}")

    estimates = np.array([np.exp(res.x[0]), np.exp(res.x[1]), res.x[2]])

    return estimates, -res.fun


def compute_hessian(function: Callable[[np.ndarray], float], x: np.ndarray, steps: tuple[float, ...]) -> np.ndarray:
    """Hessian of function at x by central finite differences, one step per coordinate."""

    x = np.asarray(x, dtype=float)
    n = len(x)

    hessian = np.zeros((n, n))
    shifts = np.diag(steps)

    f_x = function(x)

    for i in range(n):

        e_i = shifts[i]
        hessian[i, i] = (function(x + e_i) - 2 * f_x + function(x - e_i)) / steps[i]**2

        for j in range(i + 1, n):

            e_j = shifts[j]
            hessian[i, j] = (function(x + e_i + e_j) - function(x + e_i - e_j) - function(x - e_i + e_j) + function(x - e_i - e_j)) / (4*steps[i]*steps[j])
            hessian[j, i] = hessian[i, j]

    return hessian


def compute_confidence_intervals(estimates: np.ndarray, market_yields: pd.DataFrame, curve_parameters: pd.DataFrame, tenors: np.ndarray, dt: float, steps: tuple[float, ...], confidence: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Wald confidence intervals from the Hessian of the log-likelihood at the estimates.
    Joint region for the 3 parameters, as in the paper. Returns (standard errors, lower bounds, upper bounds).
    """

    def log_likelihood(x: np.ndarray) -> float:
        return compute_log_likelihood(a=x[0], vol=x[1], risk_price=x[2],
                                      market_yields=market_yields, curve_parameters=curve_parameters,
                                      tenors=tenors, dt=dt)

    hessian = compute_hessian(function=log_likelihood, x=estimates, steps=steps)

    if np.any(np.linalg.eigvalsh(-hessian) <= 0):
        warnings.warn("The Hessian is not negative definite: the estimates may not be a maximum")

    covariance = np.linalg.inv(-hessian)
    std_errors = np.sqrt(np.diag(covariance))
    multiplier = np.sqrt(chi2.ppf(confidence, df=3))
    lower_bound, upper_bound = estimates - multiplier * std_errors, estimates + multiplier * std_errors

    return std_errors, lower_bound, upper_bound