from pathlib import Path


# ---------- Vasicek ---------- #

# Vasicek base parameters

V_R0 = 0.03                           # Initial short rate
V_B = 0.04                            # Long term rate
V_A = 0.5                             # Mean reversion speed
V_VOL = 0.01                          # Volatility
V_T = 5                               # Horizon years
V_N_STEPS = 100                       # N time steps
V_N_PATHS = 10000                     # N simulated paths
V_SEED = 999                          # Random seed

V_N_PLOTS = 10                        # N displayed paths
V_A_VALUES = [0.1, 0.5, 2]            # Mean reversion speed values
V_VOL_VALUES = [0.01, 0.015, 0.02]    # Volatility values

# Output folder for figures

V_RESULTS_DIR = Path(__file__).parent / "results" / "vasicek"

# Zero-coupon curve

V_T_ZC = 30                           # Longest maturity of the curve (years)
V_N_STEPS_ZC = 1500                   # N time steps (50 per year)

# ---------- Hull-White ---------- #

# Initial curve: NSS parameters calibrated in the NSS project

HW_DATA_PATH = Path(__file__).parent / "data" / "ois_parameters_all.csv"

HW_CURVE = "ESTR"                     # Curve (ESTR or SOFR)
HW_DATE = "2026-10-02"                # Evaluation date (YYYY-MM-DD)
HW_MODEL = "nss"                      # Model (nss only, ns has no lambda2)
HW_WEIGHTING = "weighted"             # Weighting (weighted or unweighted)
HW_METHOD = "TwoStep"                 # Calibration method (TwoStep or Scipy)

# Hull-White base parameters (r0 = f(0, 0), deduced from the curve)

HW_A = 0.1                            # Mean reversion speed
HW_VOL = 0.01                         # Volatility
HW_N_PATHS = 10000                    # N simulated paths
HW_SEED = 666                         # Random seed

# Robustness check: values tested for a and σ

HW_A_VALUES = [0.05, 0.1, 0.5]        # Mean reversion speed values
HW_VOL_VALUES = [0.005, 0.01, 0.02]   # Volatility values

# Output folder for figures

HW_RESULTS_DIR = Path(__file__).parent / "results" / "hull_white"

# Zero-coupon curve

HW_T_ZC = 30                          # Longest maturity of the curve (years)
HW_N_STEPS_ZC = 1500                  # N time steps (50 per year)

# Checks: values tested for a and σ, number of seeds

HW_N_SEEDS = 50                       # N seeds for the noise vs bias check