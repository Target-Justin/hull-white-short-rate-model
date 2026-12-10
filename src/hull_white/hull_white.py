import numpy as np

from src.curves.nss_curve import compute_forward, compute_forward_derivative


def compute_theta(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, a: float, vol: float, t: np.ndarray) -> np.ndarray:
    """
    Time-dependent drift theta(t) fitting the Hull-White model to an initial
    NSS curve.

    For dr = (theta(t) - a r)dt + vol dW,
    theta(t) = df(0, t)/dt + a f(0, t) + vol^2 / (2a) * (1 - exp(-2a t)),
    f(0, t) being the instantaneous forward rate of the initial curve. With
    this theta, the model reproduces the initial zero-coupon curve for any
    a and vol.

    Args:
        beta1, beta2, beta3, beta4: NSS parameters of the initial curve
            (in decimal).
        lambda1, lambda2: NSS decay parameters (in years).
        a: Mean reversion speed (per year), strictly positive.
        vol: Volatility of the short rate (in decimal, per sqrt(year)).
        t: Dates (in years from settlement), scalar or array, non-negative.

    Returns:
        theta(t) (in decimal per year), of the same shape as t.

    Raises:
        ValueError: If a is not strictly positive, or on invalid NSS inputs
            (see compute_forward).
    """

    if a <= 0:
        raise ValueError(f"a must be strictly positive (mean reversion speed, theta divides by 2a), got a={a}")
    forward = compute_forward(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    forward_derivative = compute_forward_derivative(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    return forward_derivative + a * forward + vol**2 / (2 * a) * (1 - np.exp(-2 * a * t))


def simulate_hull_white(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, a: float, vol: float, T: float, n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """
    Simulate short rate paths under the Hull-White model with an Euler scheme.

    The short rate follows dr = (theta(t) - a r)dt + vol dW, discretised as
    r[k] = r[k-1] + (theta(t[k-1]) - a r[k-1])dt + vol * sqrt(dt) * Z, with
    Z ~ N(0, 1) and theta from compute_theta. The initial rate is not a
    parameter: it is the forward rate f(0, 0) = beta1 + beta2 of the initial
    curve.

    Args:
        beta1, beta2, beta3, beta4: NSS parameters of the initial curve
            (in decimal).
        lambda1, lambda2: NSS decay parameters (in years).
        a: Mean reversion speed (per year), strictly positive.
        vol: Volatility of the short rate (in decimal, per sqrt(year)).
        T: Simulation horizon (in years from settlement).
        n_steps: Number of time steps.
        n_paths: Number of simulated paths.
        seed: Seed of the random number generator, for reproducibility.

    Returns:
        Array of shape (n_paths, n_steps + 1): one row per path, one column
        per date, the first column being f(0, 0).
    """

    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    theta = compute_theta(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, a=a, vol=vol, t=t)
    r = np.zeros((n_paths, n_steps + 1))
    r[:, 0] = compute_forward(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=0.0)
    rng = np.random.default_rng(seed)
    for k in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        r[:, k] = r[:, k-1] + (theta[k-1] - a * r[:, k-1]) * dt + vol * np.sqrt(dt) * z
    return r