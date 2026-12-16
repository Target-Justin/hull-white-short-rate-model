import numpy as np


def compute_mc_zero_coupon(r: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Monte Carlo zero-coupon prices P(0, t) = mean(exp(-integral of r)), trapezoidal rule.
    Returns (price, standard error), one value per date of the grid, price[0] = 1.
    """

    n_paths = r.shape[0]
    area = (r[:, :-1] + r[:, 1:]) / 2 * dt
    cumulated_rate = np.cumsum(area, axis=1)
    cumulated_rate = np.concatenate((np.zeros((n_paths, 1)), cumulated_rate), axis=1)
    discount_factor = np.exp(-cumulated_rate)
    zero_coupon_price = discount_factor.mean(axis=0)
    standard_error = discount_factor.std(axis=0, ddof=1) / np.sqrt(n_paths)
    return zero_coupon_price, standard_error


def compute_mc_zero_coupon_rate(r: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Monte Carlo zero-coupon rates R(0, t) = -ln P(0, t) / t, t = 0 excluded.
    Standard error by the delta method: SE(P) / (P t). Returns (t, rate, standard error).
    """

    n_steps = r.shape[1] - 1
    t = np.linspace(0, n_steps * dt, n_steps + 1)
    zero_coupon_price, se_price = compute_mc_zero_coupon(r=r, dt=dt)
    # t = 0 excluded: the rate -ln(P) / t is not defined there
    t, zero_coupon_price, se_price = t[1:], zero_coupon_price[1:], se_price[1:]
    zc_rate, se_rate = -np.log(zero_coupon_price) / t, se_price / (zero_coupon_price * t)
    return t, zc_rate, se_rate