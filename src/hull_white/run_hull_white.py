from config import HW_SOURCE, HW_RESULTS_DIR
from src.hull_white.zero_coupon import plot_zero_coupon, plot_zero_coupon_robustness, plot_zero_coupon_seeds


def run_hull_white() -> None:
    """
    Run the Hull-White figures: Monte Carlo zero-coupon curve against the
    initial NSS curve, then the same check for several a and vol.
    """

    print(f"\n=== Hull-White fitted to the {HW_SOURCE.upper()} curve (about 1 min) ===")

    plot_zero_coupon()
    plot_zero_coupon_robustness()
    plot_zero_coupon_seeds()

    print(f"Figures saved in results/{HW_RESULTS_DIR.name}/")