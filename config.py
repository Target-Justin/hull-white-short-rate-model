from pathlib import Path


# ---------- Vasicek ---------- #

# Vasicek base parameters

R0 = 0.03                           # Initial short rate
B = 0.04                            # Long term rate
A = 0.5                             # Mean reversion speed
VOL = 0.01                          # Volatility
T = 5                               # Horizon years
N_STEPS = 100                       # N time steps
N_PATHS = 10000                     # N simulated paths
SEED = 999                          # Random seed

N_PLOTS = 10                        # N displayed paths
A_VALUES = [0.1, 0.5, 2]            # Mean reversion speed values
VOL_VALUES = [0.01, 0.015, 0.02]    # Volatility values

# Output folder for figures

RESULTS_DIR = Path(__file__).parent / "results" / "vasicek"

# Zero-coupon curve

T_ZC = 30                           # Longest maturity of the curve (years)
N_STEPS_ZC = 1500                   # N time steps (50 per year)