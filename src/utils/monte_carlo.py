import numpy as np


def compute_mc_zero_coupon(r: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Price zero-coupon bonds by Monte Carlo from simulated short rate paths.

    For each path, the short rate is integrated over time with the trapezoidal
    rule, giving the cumulated rate from 0 to every date of the grid. The
    zero-coupon price P(0, t) is the mean over paths of exp(-cumulated rate),
    and its standard error is the standard deviation over paths divided by
    sqrt(n_paths).

    Args:
        r: Simulated paths, of shape (n_paths, n_steps + 1), the first column
            being r0.
        dt: Time step of the simulation (in years).

    Returns:
        Tuple (price, standard error), each of shape (n_steps + 1,): one value
        per date of the grid, with price[0] = 1 and standard error[0] = 0.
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
    Zero-coupon rates obtained by Monte Carlo from simulated short rate paths.

    Prices zero-coupon bonds with compute_mc_zero_coupon and converts the
    prices into zero-coupon rates R(0, t) = -ln P(0, t) / t. The standard
    error of the rate is approximated by SE(P) / (P * t) (delta method).
    The date t = 0 is excluded, the rate being undefined there.

    Args:
        r: Simulated paths, of shape (n_paths, n_steps + 1), the first column
            being r0.
        dt: Time step of the simulation (in years).

    Returns:
        Tuple (maturities, rate, standard error), each of shape (n_steps,):
        one value per date of the grid except t = 0.
    """

    n_steps = r.shape[1] - 1
    t = np.linspace(0, n_steps * dt, n_steps + 1)
    zero_coupon_price, se_price = compute_mc_zero_coupon(r=r, dt=dt)
    # t = 0 excluded: the rate -ln(P) / t is not defined there
    t, zero_coupon_price, se_price = t[1:], zero_coupon_price[1:], se_price[1:]
    zc_rate, se_rate = -np.log(zero_coupon_price) / t, se_price / (zero_coupon_price * t)
    return t, zc_rate, se_rate