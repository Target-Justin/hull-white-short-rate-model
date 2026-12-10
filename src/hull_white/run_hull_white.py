from src.hull_white.zero_coupon import plot_zero_coupon, plot_zero_coupon_robustness, plot_zero_coupon_seeds


def run_hull_white() -> None:
    """
    Run the Hull-White figures: Monte Carlo zero-coupon curve against the
    initial NSS curve, then the same check for several a and vol.
    """

    plot_zero_coupon()
    plot_zero_coupon_robustness()
    plot_zero_coupon_seeds()