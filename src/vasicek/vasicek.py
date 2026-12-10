import numpy as np


def simulate_vasicek(r0: float, a: float, b: float, vol: float, T: float, n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """
    Simulate short rate paths under the Vasicek model with an Euler scheme.

    The short rate follows dr = a(b - r)dt + vol dW, discretised as
    r[k+1] = r[k] + a(b - r[k])dt + vol * sqrt(dt) * Z, with Z ~ N(0, 1).

    Args:
        r0: Initial short rate (in decimal, 0.03 = 3%).
        a: Mean reversion speed (per year).
        b: Long-term mean of the short rate (in decimal).
        vol: Volatility of the short rate (in decimal, per sqrt(year)).
        T: Simulation horizon (in years).
        n_steps: Number of time steps.
        n_paths: Number of simulated paths.
        seed: Seed of the random number generator, for reproducibility.

    Returns:
        Array of shape (n_paths, n_steps + 1): one row per path, one column
        per date, the first column being r0.
    """

    r = np.zeros((n_paths, n_steps + 1))
    r[:, 0] = r0
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    for k in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        r[:, k] = r[:, k-1] + a * (b - r[:, k-1]) * dt + vol * np.sqrt(dt) * z
    return r


def compute_vasicek_moments(r0: float, a: float, b: float, vol: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed-form mean and variance of the Vasicek short rate.

    For dr = a(b - r)dt + vol dW started at r0, r(t) is normal with
    E[r(t)] = b + (r0 - b) exp(-a t) and
    Var[r(t)] = vol^2 / (2a) * (1 - exp(-2a t)).

    Args:
        r0: Initial short rate (in decimal, 0.03 = 3%).
        a: Mean reversion speed (per year).
        b: Long-term mean of the short rate (in decimal).
        vol: Volatility of the short rate (in decimal, per sqrt(year)).
        t: Dates (in years), scalar or array.

    Returns:
        Tuple (mean, variance), each of the same shape as t.
    """

    mean = b + (r0 - b) * np.exp(-a * t)
    var = vol ** 2 / (2 * a) * (1 - np.exp(-2 * a * t))
    return mean, var


def compute_vasicek_zero_coupon_price(r0: float, a: float, b: float, vol: float, T: np.ndarray) -> np.ndarray:
    """
    Closed-form price of a zero-coupon bond under the Vasicek model.

    For dr = a(b - r)dt + vol dW started at r0, the price at time 0 of the
    zero-coupon bond paying 1 at maturity T is P(0, T) = exp(A(T) - B(T) r0),
    with B(T) = (1 - exp(-a T)) / a and
    A(T) = (B(T) - T)(b - vol^2 / (2a^2)) - vol^2 B(T)^2 / (4a).

    Args:
        r0: Initial short rate (in decimal, 0.03 = 3%).
        a: Mean reversion speed (per year).
        b: Long-term mean of the short rate (in decimal).
        vol: Volatility of the short rate (in decimal, per sqrt(year)).
        T: Maturities (in years), array.

    Returns:
        Zero-coupon price P(0, T), of the same shape as T.
    """

    B_T = (1 - np.exp(-a * T)) / a
    A_T = (B_T - T) * (b - vol**2 / (2 * a**2)) - vol**2 * B_T**2 / (4 * a)
    
    return np.exp(A_T - B_T * r0)