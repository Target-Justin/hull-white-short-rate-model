import numpy as np
import pandas as pd

from pathlib import Path


def _check(lambda1: float, lambda2: float | None, t: np.ndarray) -> None:
    """
    Check the inputs shared by the NSS curve functions.

    Raises:
        ValueError: If lambda2 is missing (NS calibration), if lambda1 or
            lambda2 is not strictly positive, or if any t is negative.
    """

    if pd.isna(lambda2):
        raise ValueError("lambda2 is missing: these formulas require NSS parameters, got an NS calibration (Beta4 and Lambda2 empty)")
    if lambda1 <= 0 or lambda2 <= 0:
        raise ValueError(f"lambda1 and lambda2 must be strictly positive, got lambda1={lambda1}, lambda2={lambda2}")
    if np.any(t < 0):
        raise ValueError(f"t must be non-negative (years from settlement), got min(t)={np.min(t)}")


def compute_forward(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, t: np.ndarray) -> np.ndarray:
    """
    Instantaneous forward rate f(0, t) of a Nelson-Siegel-Svensson curve.

    With u1 = t / lambda1 and u2 = t / lambda2,
    f(0, t) = beta1 + beta2 exp(-u1) + beta3 u1 exp(-u1) + beta4 u2 exp(-u2),
    obtained as d/dt [t y(t)], y being the NSS zero-coupon rate. At t = 0 it
    equals the short rate beta1 + beta2.

    Args:
        beta1, beta2, beta3, beta4: NSS level, slope and curvature
            parameters (in decimal, 0.03 = 3%).
        lambda1, lambda2: NSS decay parameters (in years).
        t: Dates (in years from settlement, ACT/360 for the OIS curves),
            scalar or array, non-negative.

    Returns:
        Forward rate f(0, t) (in decimal), of the same shape as t.

    Raises:
        ValueError: See _check.
    """

    _check(lambda1=lambda1, lambda2=lambda2, t=t)
    u1 = t / lambda1
    u2 = t / lambda2
    return beta1 + beta2 * np.exp(-u1) + beta3 * u1 * np.exp(-u1) + beta4 * u2 * np.exp(-u2)


def compute_forward_derivative(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, t: np.ndarray) -> np.ndarray:
    """
    Time derivative of the instantaneous forward rate of a Nelson-Siegel-
    Svensson curve.

    With u1 = t / lambda1 and u2 = t / lambda2,
    df(0, t)/dt = -beta2 / lambda1 exp(-u1)
                  + beta3 / lambda1 (1 - u1) exp(-u1)
                  + beta4 / lambda2 (1 - u2) exp(-u2).
    Used in the Hull-White theta(t).

    Args:
        beta1, beta2, beta3, beta4: NSS level, slope and curvature
            parameters (in decimal, 0.03 = 3%). beta1 does not appear in the
            formula, but is kept for the same signature as compute_forward.
        lambda1, lambda2: NSS decay parameters (in years).
        t: Dates (in years from settlement, ACT/360 for the OIS curves),
            scalar or array, non-negative.

    Returns:
        Derivative df(0, t)/dt (in decimal per year), of the same shape as t.

    Raises:
        ValueError: See _check.
    """

    _check(lambda1=lambda1, lambda2=lambda2, t=t)
    u1 = t / lambda1
    u2 = t / lambda2
    return -beta2 / lambda1 * np.exp(-u1) + beta3 / lambda1 * (1-u1) * np.exp(-u1) + beta4 / lambda2 * (1-u2) * np.exp(-u2)


def compute_zero_coupon_rate(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, t: np.ndarray) -> np.ndarray:
    """
    Continuously compounded zero-coupon rate of a Nelson-Siegel-Svensson
    curve.

    With u1 = t / lambda1 and u2 = t / lambda2,
    y(t) = beta1 + beta2 (1 - exp(-u1)) / u1
           + beta3 [(1 - exp(-u1)) / u1 - exp(-u1)]
           + beta4 [(1 - exp(-u2)) / u2 - exp(-u2)],
    the average of the forward rate between 0 and t. Used as the target curve
    of the Hull-White Monte Carlo.

    Args:
        beta1, beta2, beta3, beta4: NSS level, slope and curvature
            parameters (in decimal, 0.03 = 3%).
        lambda1, lambda2: NSS decay parameters (in years).
        t: Maturities (in years from settlement, ACT/360 for the OIS curves),
            scalar or array, strictly positive.

    Returns:
        Zero-coupon rate y(t) (in decimal), of the same shape as t.

    Raises:
        ValueError: See _check, and if any t is 0 (0/0, the limit being the
            short rate beta1 + beta2).
    """

    _check(lambda1=lambda1, lambda2=lambda2, t=t)
    if np.any(t == 0):
        raise ValueError(f"t must be strictly positive for the zero-coupon rate (0/0 at t=0, the limit being the short rate Beta1 + Beta2), got min(t)={np.min(t)}")
    u1 = t / lambda1
    u2 = t / lambda2
    return beta1 + beta2 * (1 - np.exp(-u1)) / u1 + beta3 * ((1 - np.exp(-u1)) / u1 - np.exp(-u1)) + beta4 * ((1 - np.exp(-u2)) / u2 - np.exp(-u2))


def load_nss_parameters(path: Path, curve: str, date: str, model: str, weighting: str, method: str) -> tuple[float, float, float, float, float, float]:
    """
    Load the parameters of one calibrated curve from the NSS project results.

    Reads the parameters file (ois_parameters_all.csv, one row per curve,
    date, model, weighting and method), keeps the only row matching the five
    criteria and converts the betas from % to decimal. The lambdas are kept
    in years.

    Args:
        path: Path of the parameters file.
        curve: Curve name ("ESTR" or "SOFR").
        date: Evaluation date ("YYYY-MM-DD").
        model: "nss" or "ns" (an NS row has no beta4 and lambda2, so the
            curve functions reject it).
        weighting: "weighted" or "unweighted".
        method: Calibration method ("TwoStep" or "Scipy").

    Returns:
        Tuple (beta1, beta2, beta3, beta4, lambda1, lambda2), the betas in
        decimal, in the order expected by the curve functions.

    Raises:
        ValueError: If the criteria do not match exactly one row.
    """

    nss_ois_parameters = pd.read_csv(path)
    nss_ois_parameters = nss_ois_parameters[(nss_ois_parameters["Curve"] == curve) & (nss_ois_parameters["Date"] == date)
                                            & (nss_ois_parameters["Model"] == model) & (nss_ois_parameters["Weighting"] == weighting)
                                            & (nss_ois_parameters["Method"] == method)]
    if nss_ois_parameters.shape[0] != 1:
        raise ValueError(f"Expected exactly 1 row in {path}, got {nss_ois_parameters.shape[0]} for Curve={curve}, Date={date}, Model={model}, Weighting={weighting}, Method={method}")
    nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4"]] = nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4"]] / 100
    beta1, beta2, beta3, beta4, lambda1, lambda2 = nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4", "Lambda1", "Lambda2"]].iloc[0]
    return beta1, beta2, beta3, beta4, lambda1, lambda2