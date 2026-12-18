from config import V_A_VALUES, V_VOL_VALUES, V_RESULTS_DIR
from src.vasicek.sensitivity import plot_parameter_sensitivity
from src.vasicek.moments import plot_moments_check
from src.vasicek.zero_coupon import plot_zero_coupon


def run_vasicek() -> None:
    """
    Run the Vasicek figures: sensitivity to a and vol, moments check, and
    Monte Carlo zero-coupon curve against the closed form.
    """

    print("\n=== Vasicek ===")

    plot_parameter_sensitivity("a", V_A_VALUES)
    plot_parameter_sensitivity("vol", V_VOL_VALUES)
    plot_moments_check()
    plot_zero_coupon()

    print(f"Figures saved in results/{V_RESULTS_DIR.name}/")