import numpy as np
import pandas as pd


def _check(lambda1: float, lambda2: float | None, t: np.ndarray) -> None:
    """Reject NS parameters (no lambda2), non-positive lambdas and negative t."""

    if pd.isna(lambda2):
        raise ValueError("lambda2 is missing: NSS parameters required, not NS")
    if lambda1 <= 0 or lambda2 <= 0:
        raise ValueError(f"lambda1 and lambda2 must be strictly positive, got {lambda1}, {lambda2}")
    if np.any(t < 0):
        raise ValueError(f"t must be non-negative, got min(t)={np.min(t)}")


def compute_forward(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, t: np.ndarray) -> np.ndarray:
    """
    NSS instantaneous forward rate f(0, t), with u_i = t / lambda_i:
    f = beta1 + beta2 e^{-u1} + beta3 u1 e^{-u1} + beta4 u2 e^{-u2}.
    Betas in decimal, lambdas and t in years. f(0, 0) = beta1 + beta2.
    """

    _check(lambda1=lambda1, lambda2=lambda2, t=t)
    u1 = t / lambda1
    u2 = t / lambda2
    return beta1 + beta2 * np.exp(-u1) + beta3 * u1 * np.exp(-u1) + beta4 * u2 * np.exp(-u2)


def compute_forward_derivative(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, t: np.ndarray) -> np.ndarray:
    """
    Time derivative of the NSS forward rate, used in theta(t):
    df/dt = -beta2/lambda1 e^{-u1} + beta3/lambda1 (1 - u1) e^{-u1} + beta4/lambda2 (1 - u2) e^{-u2}.
    """

    _check(lambda1=lambda1, lambda2=lambda2, t=t)
    u1 = t / lambda1
    u2 = t / lambda2
    return -beta2 / lambda1 * np.exp(-u1) + beta3 / lambda1 * (1-u1) * np.exp(-u1) + beta4 / lambda2 * (1-u2) * np.exp(-u2)


def compute_zero_coupon_rate(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, t: np.ndarray) -> np.ndarray:
    """
    NSS continuously compounded zero-coupon rate y(t), the average of f(0, s) over [0, t]:
    y = beta1 + beta2 (1 - e^{-u1})/u1 + beta3 [(1 - e^{-u1})/u1 - e^{-u1}] + beta4 [(1 - e^{-u2})/u2 - e^{-u2}].
    t must be strictly positive.
    """

    _check(lambda1=lambda1, lambda2=lambda2, t=t)
    if np.any(t == 0):
        raise ValueError(f"t must be strictly positive for the zero-coupon rate, got min(t)={np.min(t)}")
    u1 = t / lambda1
    u2 = t / lambda2
    return beta1 + beta2 * (1 - np.exp(-u1)) / u1 + beta3 * ((1 - np.exp(-u1)) / u1 - np.exp(-u1)) + beta4 * ((1 - np.exp(-u2)) / u2 - np.exp(-u2))