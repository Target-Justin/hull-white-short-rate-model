import numpy as np
import pandas as pd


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