import numpy as np


def simulate_vasicek(r0: float, a: float, b: float, vol: float, T: float, n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """Euler simulation of dr = a(b - r) dt + vol dW. Returns an array of shape (n_paths, n_steps + 1)."""

    r = np.zeros((n_paths, n_steps + 1))
    r[:, 0] = r0
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    for k in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        r[:, k] = r[:, k-1] + a * (b - r[:, k-1]) * dt + vol * np.sqrt(dt) * z
    return r


def compute_vasicek_moments(r0: float, a: float, b: float, vol: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form moments: E[r(t)] = b + (r0 - b) e^{-at}, Var[r(t)] = vol^2 / (2a) (1 - e^{-2at})."""

    mean = b + (r0 - b) * np.exp(-a * t)
    var = vol ** 2 / (2 * a) * (1 - np.exp(-2 * a * t))
    return mean, var


def compute_vasicek_zero_coupon_price(r0: float, a: float, b: float, vol: float, T: np.ndarray) -> np.ndarray:
    """
    Closed-form Vasicek zero-coupon price P(0, T) = exp(A(T) - B(T) r0), with
    B = (1 - e^{-aT}) / a and A = (B - T)(b - vol^2 / (2a^2)) - vol^2 B^2 / (4a).
    """

    B_T = (1 - np.exp(-a * T)) / a
    A_T = (B_T - T) * (b - vol**2 / (2 * a**2)) - vol**2 * B_T**2 / (4 * a)
    
    return np.exp(A_T - B_T * r0)