from config import A_VALUES, VOL_VALUES
from src.sensitivity import plot_parameter_sensitivity

def run_vasicek():
    plot_parameter_sensitivity("a", A_VALUES)
    plot_parameter_sensitivity("vol", VOL_VALUES)