import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import PercentFormatter

from config import R0, A, B, VOL, N_PATHS, SEED, T_ZC, N_STEPS_ZC, RESULTS_DIR
from src.vasicek.vasicek import simulate_vasicek


def mc_zero_coupon(r: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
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


def plot_zero_coupon(n_se: float = 2) -> None:
    """
    Plot the Vasicek zero-coupon yield curve obtained by Monte Carlo.

    Simulates the model up to T_ZC with the base parameters from config.py,
    prices zero-coupon bonds for every maturity of the grid with
    mc_zero_coupon, and converts the prices into zero-coupon yields
    R(0, t) = -ln P(0, t) / t. The curve is drawn with a band of n_se Monte
    Carlo standard errors, the standard error of the yield being approximated
    by SE(P) / (P * t). The figure is saved in RESULTS_DIR.

    Args:
        n_se: Width of the band, in Monte Carlo standard errors.
    """

    r = simulate_vasicek(r0=R0, a=A, b=B, vol=VOL, T=T_ZC, n_steps=N_STEPS_ZC, n_paths=N_PATHS, seed=SEED)
    dt = T_ZC / N_STEPS_ZC
    t = np.linspace(0, T_ZC, N_STEPS_ZC + 1)
    price, se_price = mc_zero_coupon(r, dt)
    # t = 0 excluded: the yield -ln(P) / t is not defined there
    t, price, se_price = t[1:], price[1:], se_price[1:]
    zc_yield, se_yield = -np.log(price) / t, se_price / (price * t)

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ax.fill_between(t, zc_yield - n_se * se_yield, zc_yield + n_se * se_yield, color="tab:blue", alpha=0.15, linewidth=0, label=f"± {n_se} SE")
    ax.plot(t, zc_yield, color="tab:blue", linewidth=2, label="Monte Carlo zero-coupon yield")
    ax.axhline(B, linestyle="--", color="black", linewidth=1, label="b")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Zero-coupon yield")
    ax.legend(frameon=False)
    ax.set_title(f"Vasicek zero-coupon curve by Monte Carlo "
                 f"(r0 = {R0:.1%}, b = {B:.1%}, a = {A}, σ = {VOL:.1%}, {N_PATHS} paths, Δt = {dt})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "zero_coupon_curve.png", dpi=150, bbox_inches="tight")
    plt.show()