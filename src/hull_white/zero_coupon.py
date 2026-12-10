import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import PercentFormatter

from config import (HW_DATA_PATH, HW_CURVE, HW_DATE, HW_MODEL, HW_WEIGHTING, HW_METHOD,
                    HW_A, HW_VOL, HW_N_PATHS, HW_SEED, HW_A_VALUES, HW_VOL_VALUES, HW_T_ZC,
                    HW_N_STEPS_ZC, HW_RESULTS_DIR, HW_N_SEEDS)
from src.curves.nss_curve import load_nss_parameters, compute_zero_coupon_rate
from src.hull_white.hull_white import simulate_hull_white
from src.utils.monte_carlo import compute_mc_zero_coupon_rate


def plot_zero_coupon(n_se: float = 2) -> None:
    """
    Plot the Hull-White zero-coupon rate curve obtained by Monte Carlo against
    the initial NSS curve, and the gap between the two in basis points.

    Loads the NSS parameters of the curve selected in config.py, simulates the
    model up to HW_T_ZC and computes the zero-coupon rates
    R(0, t) = -ln P(0, t) / t for every maturity of the grid with
    compute_mc_zero_coupon_rate, t = 0 being excluded. Since theta(t) is
    fitted to the initial curve, the Monte Carlo rates should match the NSS
    rates from compute_zero_coupon_rate for any a and vol, up to the Monte
    Carlo noise and the Euler bias. The Monte Carlo curve is drawn with a band
    of n_se standard errors, the standard error of the rate being approximated
    by SE(P) / (P * t). The figure is saved in HW_RESULTS_DIR.

    Args:
        n_se: Width of the band, in Monte Carlo standard errors.
    """

    beta1, beta2, beta3, beta4, lambda1, lambda2 = load_nss_parameters(path=HW_DATA_PATH, curve=HW_CURVE, date=HW_DATE, model=HW_MODEL,
                                                                       weighting=HW_WEIGHTING, method=HW_METHOD)
    r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                            a=HW_A, vol=HW_VOL, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=HW_N_PATHS, seed=HW_SEED)
    dt = HW_T_ZC / HW_N_STEPS_ZC
    t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=r, dt=dt)

    nss_rate = compute_zero_coupon_rate(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    # Gap in basis points (1 bp = 1e-4 in decimal)
    gap_bp, se_bp = (zc_rate - nss_rate) * 1e4, se_rate * 1e4

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    ax = axes[0]
    ax.fill_between(t, zc_rate - n_se * se_rate, zc_rate + n_se * se_rate, color="tab:blue", alpha=0.15, linewidth=0, label=f"Monte Carlo ± {n_se} SE")
    ax.plot(t, zc_rate, color="tab:blue", linewidth=2, label="Monte Carlo")
    ax.plot(t, nss_rate, color="black", linestyle="--", linewidth=1, label="Initial NSS curve")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_ylabel("Zero-coupon rate")
    ax.set_title("Zero-coupon curve")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.fill_between(t, -n_se * se_bp, n_se * se_bp, color="tab:blue", alpha=0.15, linewidth=0, label=f"± {n_se} SE")
    ax.plot(t, gap_bp, color="tab:red", linewidth=1.5, label="Monte Carlo − NSS")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Gap (bp)")
    ax.set_title("Monte Carlo minus initial curve")
    ax.legend(frameon=False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Maturity (years)")
    fig.suptitle(f"Hull-White zero-coupon curve: Monte Carlo vs initial curve "
                 f"({HW_CURVE} {HW_DATE}, a = {HW_A}, σ = {HW_VOL:.1%}, {HW_N_PATHS} paths, Δt = {dt})")
    HW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HW_RESULTS_DIR / "zero_coupon_curve.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_zero_coupon_robustness(n_se: float = 2) -> None:
    """
    Check that the Hull-White model fits the initial NSS curve for any mean
    reversion speed and volatility.

    Loads the NSS parameters of the curve selected in config.py and, for every
    pair (a, vol) of HW_A_VALUES x HW_VOL_VALUES, simulates the model up to
    HW_T_ZC with the same seed, converts the Monte Carlo zero-coupon prices
    into rates with compute_mc_zero_coupon_rate and computes the gap to the
    NSS rates in basis points. Draws one subplot per volatility, with one gap
    curve per mean reversion speed and the band of n_se standard errors of
    the noisiest one (the smallest a). Since theta(t) is fitted to the
    initial curve, every gap should stay close to 0, up to the Monte Carlo
    noise and the Euler bias. The figure is saved in HW_RESULTS_DIR.

    Args:
        n_se: Width of the band, in Monte Carlo standard errors.
    """

    beta1, beta2, beta3, beta4, lambda1, lambda2 = load_nss_parameters(path=HW_DATA_PATH, curve=HW_CURVE, date=HW_DATE, model=HW_MODEL,
                                                                       weighting=HW_WEIGHTING, method=HW_METHOD)
    dt = HW_T_ZC / HW_N_STEPS_ZC

    fig, axes = plt.subplots(1, len(HW_VOL_VALUES), figsize=(15, 4.5), sharey=True, constrained_layout=True)

    for ax, vol in zip(axes, HW_VOL_VALUES):
        max_se_bp = 0
        for a in HW_A_VALUES:
            r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                                    a=a, vol=vol, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=HW_N_PATHS, seed=HW_SEED)
            t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=r, dt=dt)
            nss_rate = compute_zero_coupon_rate(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
            # Gap in basis points (1 bp = 1e-4 in decimal)
            gap_bp, se_bp = (zc_rate - nss_rate) * 1e4, se_rate * 1e4
            # The band of the noisiest a is the widest one
            max_se_bp = np.maximum(max_se_bp, se_bp)
            ax.plot(t, gap_bp, linewidth=1.5, label=f"a = {a}")
        ax.fill_between(t, -n_se * max_se_bp, n_se * max_se_bp, color="grey", alpha=0.15, linewidth=0, label=f"± {n_se} SE (widest)")
        ax.axhline(0, color="black", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Maturity (years)")
        ax.set_title(f"σ = {vol:.1%}")
    axes[0].set_ylabel("Monte Carlo − NSS (bp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(HW_A_VALUES) + 1, frameon=False)
    fig.suptitle(f"Hull-White zero-coupon curve: gap to the initial curve for several a and σ "
                 f"({HW_CURVE} {HW_DATE}, {HW_N_PATHS} paths, Δt = {dt})")
    HW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HW_RESULTS_DIR / "zero_coupon_robustness.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_zero_coupon_seeds(n_se: float = 2) -> None:
    """
    Separate the Monte Carlo noise from the discretisation bias, by averaging
    the gap to the initial NSS curve over many seeds.

    Loads the NSS parameters of the curve selected in config.py and simulates
    the model up to HW_T_ZC with HW_A and HW_VOL for HW_N_SEEDS seeds. For
    each seed, the Monte Carlo zero-coupon rates (compute_mc_zero_coupon_rate)
    are compared to the NSS rates (compute_zero_coupon_rate). The mean gap
    over the seeds is drawn with a band of n_se standard errors of the mean,
    against the discretisation bias, measured with vol = 0: the model is then
    deterministic, its exact solution is r(t) = f(0, t), and the whole gap
    comes from the Euler scheme and the trapezoidal rule. If the Monte Carlo
    is unbiased, the mean gap matches this bias, and the corrected gap (mean
    gap minus bias) stays within its band around 0. The figure is saved in
    HW_RESULTS_DIR.

    Args:
        n_se: Width of the bands, in standard errors of the mean.
    """

    beta1, beta2, beta3, beta4, lambda1, lambda2 = load_nss_parameters(path=HW_DATA_PATH, curve=HW_CURVE, date=HW_DATE, model=HW_MODEL,
                                                                       weighting=HW_WEIGHTING, method=HW_METHOD)
    dt = HW_T_ZC / HW_N_STEPS_ZC

    # Discretisation bias: with vol = 0 the paths are deterministic and the
    # exact zero-coupon rate is the NSS rate. Two identical paths, as the
    # standard error over a single path would divide by 0
    r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                            a=HW_A, vol=0.0, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=2, seed=HW_SEED)
    t, euler_rate, _ = compute_mc_zero_coupon_rate(r=r, dt=dt)
    nss_rate = compute_zero_coupon_rate(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    # Gaps in basis points (1 bp = 1e-4 in decimal)
    euler_bias_bp = (euler_rate - nss_rate) * 1e4

    # Gap to the NSS curve for every seed, of shape (HW_N_SEEDS, n_steps)
    gaps_bp = []
    for seed in range(HW_N_SEEDS):
        r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                                a=HW_A, vol=HW_VOL, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=HW_N_PATHS, seed=seed)
        _, zc_rate, _ = compute_mc_zero_coupon_rate(r=r, dt=dt)
        gaps_bp.append((zc_rate - nss_rate) * 1e4)
    gaps_bp = np.array(gaps_bp)

    mean_gap_bp = gaps_bp.mean(axis=0)
    # Standard error of the mean over the seeds (not the Monte Carlo SE of one seed)
    se_mean_bp = gaps_bp.std(axis=0, ddof=1) / np.sqrt(HW_N_SEEDS)
    corrected_gap_bp = mean_gap_bp - euler_bias_bp

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True)

    ax = axes[0]
    ax.fill_between(t, mean_gap_bp - n_se * se_mean_bp, mean_gap_bp + n_se * se_mean_bp, color="tab:blue", alpha=0.15, linewidth=0, label=f"± {n_se} SE of the mean")
    ax.plot(t, mean_gap_bp, color="tab:blue", linewidth=1.5, label=f"Mean gap over {HW_N_SEEDS} seeds")
    ax.plot(t, euler_bias_bp, color="black", linestyle="--", linewidth=1, label="Discretisation bias (σ = 0)")
    ax.set_ylabel("Gap (bp)")
    ax.set_title("Monte Carlo − NSS, mean over seeds")

    ax = axes[1]
    ax.fill_between(t, -n_se * se_mean_bp, n_se * se_mean_bp, color="tab:blue", alpha=0.15, linewidth=0, label=f"± {n_se} SE of the mean")
    ax.plot(t, corrected_gap_bp, color="tab:red", linewidth=1.5, label="Mean gap − discretisation bias")
    ax.set_title("Corrected gap")

    for ax in axes:
        ax.axhline(0, color="black", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Maturity (years)")
        ax.legend(frameon=False)
    fig.suptitle(f"Hull-White zero-coupon curve: Monte Carlo noise vs discretisation bias "
                 f"({HW_CURVE} {HW_DATE}, a = {HW_A}, σ = {HW_VOL:.1%}, {HW_N_SEEDS} seeds × {HW_N_PATHS} paths, Δt = {dt})")
    HW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HW_RESULTS_DIR / "zero_coupon_seeds.png", dpi=150, bbox_inches="tight")
    plt.show()