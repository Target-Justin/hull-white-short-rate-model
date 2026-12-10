import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import PercentFormatter

from config import V_R0, V_A, V_B, V_VOL, V_N_PATHS, V_SEED, V_T_ZC, V_N_STEPS_ZC, V_RESULTS_DIR
from src.utils.monte_carlo import compute_mc_zero_coupon_rate
from src.vasicek.vasicek import simulate_vasicek, compute_vasicek_zero_coupon_price


def plot_zero_coupon(n_se: float = 2) -> None:
    """
    Plot the Vasicek zero-coupon rate curve obtained by Monte Carlo against
    the closed-form curve, and the gap between the two in basis points.

    Simulates the model up to V_T_ZC with the base parameters from config.py
    and computes the zero-coupon rates R(0, t) = -ln P(0, t) / t for every
    maturity of the grid with compute_mc_zero_coupon_rate, t = 0 being
    excluded. The closed-form rates come from
    compute_vasicek_zero_coupon_price. The Monte Carlo curve is drawn with a
    band of n_se standard errors, the standard error of the rate being
    approximated by SE(P) / (P * t). The figure is saved in V_RESULTS_DIR.

    Args:
        n_se: Width of the band, in Monte Carlo standard errors.
    """

    r = simulate_vasicek(r0=V_R0, a=V_A, b=V_B, vol=V_VOL, T=V_T_ZC, n_steps=V_N_STEPS_ZC, n_paths=V_N_PATHS, seed=V_SEED)
    dt = V_T_ZC / V_N_STEPS_ZC
    t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=r, dt=dt)

    closed_rate = -np.log(compute_vasicek_zero_coupon_price(r0=V_R0, a=V_A, b=V_B, vol=V_VOL, T=t)) / t
    # Gap in basis points (1 bp = 1e-4 in decimal)
    gap_bp, se_bp = (zc_rate - closed_rate) * 1e4, se_rate * 1e4

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    ax = axes[0]
    ax.fill_between(t, zc_rate - n_se * se_rate, zc_rate + n_se * se_rate, color="tab:blue", alpha=0.15, linewidth=0, label=f"Monte Carlo ± {n_se} SE")
    ax.plot(t, zc_rate, color="tab:blue", linewidth=2, label="Monte Carlo")
    ax.plot(t, closed_rate, color="black", linestyle="--", linewidth=1, label="Closed form")
    ax.axhline(V_B, linestyle=":", color="grey", linewidth=1, label="b")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_ylabel("Zero-coupon rate")
    ax.set_title("Zero-coupon curve")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.fill_between(t, -n_se * se_bp, n_se * se_bp, color="tab:blue", alpha=0.15, linewidth=0, label=f"± {n_se} SE")
    ax.plot(t, gap_bp, color="tab:red", linewidth=1.5, label="Monte Carlo − closed form")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Gap (bp)")
    ax.set_title("Monte Carlo minus closed form")
    ax.legend(frameon=False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Maturity (years)")
    fig.suptitle(f"Vasicek zero-coupon curve: Monte Carlo vs closed form "
                 f"(r0 = {V_R0:.1%}, b = {V_B:.1%}, a = {V_A}, σ = {V_VOL:.1%}, {V_N_PATHS} paths, Δt = {dt})")
    V_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(V_RESULTS_DIR / "zero_coupon_curve.png", dpi=150, bbox_inches="tight")
    plt.show()