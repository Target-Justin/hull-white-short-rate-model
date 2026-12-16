import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import PercentFormatter

from config import (HW_SOURCE, HW_ECB_DIR, HW_ECB_FILES, HW_ECB_DATE,
                    HW_OIS_PATH, HW_CURVE, HW_OIS_DATE, HW_MODEL, HW_WEIGHTING, HW_METHOD,
                    HW_A, HW_VOL, HW_N_PATHS, HW_SEED, HW_A_VALUES, HW_VOL_VALUES,
                    HW_RESULTS_DIR, HW_T_ZC, HW_N_STEPS_ZC, HW_N_SEEDS)
from src.curves.load_parameters import load_ois_parameters, load_ecb_parameters
from src.curves.nss_curve import compute_zero_coupon_rate
from src.hull_white.hull_white import simulate_hull_white
from src.utils.monte_carlo import compute_mc_zero_coupon_rate


def _load_initial_curve() -> tuple[tuple[float, float, float, float, float, float], str]:
    if HW_SOURCE == "ecb":
        return load_ecb_parameters(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES, date=HW_ECB_DATE), f"ECB AAA {HW_ECB_DATE}"
    elif HW_SOURCE == "ois":
        return load_ois_parameters(path=HW_OIS_PATH, curve=HW_CURVE, date=HW_OIS_DATE, model=HW_MODEL,
                                   weighting=HW_WEIGHTING, method=HW_METHOD), f"{HW_CURVE} {HW_OIS_DATE}"
    else:
        raise ValueError(f"Unknown source {HW_SOURCE}, expected ecb or ois")


def plot_zero_coupon(n_se: float = 2) -> None:
    """Monte Carlo zero-coupon curve vs the initial NSS curve, and the gap in bp (band of n_se standard errors)."""

    (beta1, beta2, beta3, beta4, lambda1, lambda2), curve_label = _load_initial_curve()
    r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                            a=HW_A, vol=HW_VOL, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=HW_N_PATHS, seed=HW_SEED)
    dt = HW_T_ZC / HW_N_STEPS_ZC
    t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=r, dt=dt)

    nss_rate = compute_zero_coupon_rate(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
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
                 f"({curve_label}, a = {HW_A}, σ = {HW_VOL:.1%}, {HW_N_PATHS} paths, Δt = {dt})")
    HW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HW_RESULTS_DIR / f"zero_coupon_curve_{HW_SOURCE}.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_zero_coupon_robustness(n_se: float = 2) -> None:
    """Gap to the initial NSS curve for every (a, vol) in the grid: it should stay near 0 for all of them."""

    (beta1, beta2, beta3, beta4, lambda1, lambda2), curve_label = _load_initial_curve()
    dt = HW_T_ZC / HW_N_STEPS_ZC

    fig, axes = plt.subplots(1, len(HW_VOL_VALUES), figsize=(15, 4.5), sharey=True, constrained_layout=True)

    for ax, vol in zip(axes, HW_VOL_VALUES):
        max_se_bp = 0
        for a in HW_A_VALUES:
            r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                                    a=a, vol=vol, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=HW_N_PATHS, seed=HW_SEED)
            t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=r, dt=dt)
            nss_rate = compute_zero_coupon_rate(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
            gap_bp, se_bp = (zc_rate - nss_rate) * 1e4, se_rate * 1e4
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
                 f"({curve_label}, {HW_N_PATHS} paths, Δt = {dt})")
    HW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HW_RESULTS_DIR / f"zero_coupon_robustness_{HW_SOURCE}.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_zero_coupon_seeds(n_se: float = 2) -> None:
    """
    Separate Monte Carlo noise from discretisation bias: mean gap over HW_N_SEEDS seeds
    vs the Euler bias measured with vol = 0 (deterministic model, exact solution r(t) = f(0, t)).
    """

    (beta1, beta2, beta3, beta4, lambda1, lambda2), curve_label = _load_initial_curve()
    dt = HW_T_ZC / HW_N_STEPS_ZC

    r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                            a=HW_A, vol=0.0, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=2, seed=HW_SEED)
    t, euler_rate, _ = compute_mc_zero_coupon_rate(r=r, dt=dt)
    nss_rate = compute_zero_coupon_rate(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    euler_bias_bp = (euler_rate - nss_rate) * 1e4

    gaps_bp = []
    for seed in range(HW_N_SEEDS):
        r = simulate_hull_white(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2,
                                a=HW_A, vol=HW_VOL, T=HW_T_ZC, n_steps=HW_N_STEPS_ZC, n_paths=HW_N_PATHS, seed=seed)
        _, zc_rate, _ = compute_mc_zero_coupon_rate(r=r, dt=dt)
        gaps_bp.append((zc_rate - nss_rate) * 1e4)
    gaps_bp = np.array(gaps_bp)

    mean_gap_bp = gaps_bp.mean(axis=0)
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
                 f"({curve_label}, a = {HW_A}, σ = {HW_VOL:.1%}, {HW_N_SEEDS} seeds × {HW_N_PATHS} paths, Δt = {dt})")
    HW_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HW_RESULTS_DIR / f"zero_coupon_seeds_{HW_SOURCE}.png", dpi=150, bbox_inches="tight")
    plt.show()
