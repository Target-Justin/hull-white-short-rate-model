from config import A_VALUES, VOL_VALUES
from src.vasicek.sensitivity import plot_parameter_sensitivity
from src.vasicek.moments import plot_moments_check


def run_vasicek():
    plot_parameter_sensitivity("a", A_VALUES)
    plot_parameter_sensitivity("vol", VOL_VALUES)
    plot_moments_check()