from pathlib import Path


# ---------- Vasicek ---------- #

# Vasicek base parameters

V_R0 = 0.03                           # Initial short rate
V_B = 0.04                            # Long-term mean
V_A = 0.5                             # Mean reversion speed
V_VOL = 0.01                          # Volatility
V_T = 5                               # Horizon (years)
V_N_STEPS = 100                       # N time steps
V_N_PATHS = 10000                     # N simulated paths
V_SEED = 999                          # Random seed

V_N_PLOTS = 10                        # N displayed paths
V_A_VALUES = [0.1, 0.5, 2]            # Mean reversion speed values
V_VOL_VALUES = [0.01, 0.015, 0.02]    # Volatility values

# Zero-coupon curve

V_T_ZC = 30                           # Longest maturity of the curve (years)
V_N_STEPS_ZC = 1500                   # N time steps (50 per year)

# Output folder for figures

V_RESULTS_DIR = Path(__file__).parent / "results" / "vasicek"


# ---------- Hull-White ---------- #

# Initial curve

HW_SOURCE = "ecb"                     # Source of the initial curve (ecb or ois)

# ECB AAA curve

HW_ECB_DIR = Path(__file__).parent / "data" / "ecb"
HW_ECB_FILES = {"aaa_beta0.csv": "Beta1", "aaa_beta1.csv": "Beta2", "aaa_beta2.csv": "Beta3",
                "aaa_beta3.csv": "Beta4", "aaa_tau1.csv": "Lambda1", "aaa_tau2.csv": "Lambda2"}
HW_ECB_DATE = "2026-12-09"            # Curve date (YYYY-MM-DD, business day)

# OIS curve (NSS project, not versioned)

HW_OIS_PATH = Path(__file__).parent / "data" / "ois_parameters_all.csv"
HW_CURVE = "ESTR"                     # Curve (ESTR or SOFR)
HW_OIS_DATE = "2026-10-02"            # Evaluation date (YYYY-MM-DD)
HW_MODEL = "nss"                      # Model (nss only, ns has no lambda2)
HW_WEIGHTING = "weighted"             # Weighting (weighted or unweighted)
HW_METHOD = "TwoStep"                 # Calibration method (TwoStep or Scipy)

# Hull-White base parameters

HW_A = 0.1                            # Mean reversion speed
HW_VOL = 0.01                         # Volatility
HW_N_PATHS = 10000                    # N simulated paths
HW_SEED = 666                         # Random seed

# Robustness check

HW_A_VALUES = [0.05, 0.1, 0.5]        # Mean reversion speed values
HW_VOL_VALUES = [0.005, 0.01, 0.02]   # Volatility values

# Zero-coupon curve

HW_T_ZC = 30                          # Longest maturity of the curve (years)
HW_N_STEPS_ZC = 1500                  # N time steps (50 per year)

# Noise vs bias check

HW_N_SEEDS = 50                       # N seeds for the noise vs bias check

# Output folder for figures

HW_RESULTS_DIR = Path(__file__).parent / "results" / "hull_white"


# ---------- Estimation (Kladívko-Rusý) ---------- #

# Market data: rates in decimal

MLE_TENORS = [0.25, 1, 2, 5, 10, 15]                             # Tenors (years)
MLE_TENORS_FULL = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 10, 15]       # Tenors that make the error covariance nearly singular
MLE_START = "2024-12-09"                                         # First curve date (YYYY-MM-DD)
MLE_END = HW_ECB_DATE                                            # Last curve date (YYYY-MM-DD)
MLE_DT = 1 / 252                                                 # Time step between two curves (years)

# Optimisation (Nelder-Mead on log a, log vol, risk price)

MLE_A0 = 0.1                          # Initial mean reversion speed
MLE_VOL0 = 0.005                      # Initial volatility
MLE_RISK_PRICE0 = 0.1                 # Initial market price of risk (not 0)
MLE_OPTIONS = {"xatol": 1e-4, "fatol": 1e-3, "maxiter": 2000}

# Confidence intervals (Wald)

MLE_HESSIAN_STEPS = (1e-3, 1e-5, 0.02)   # Finite difference steps for a, vol, risk price
MLE_CONFIDENCE = 0.95                    # Confidence level (joint region, as in the paper)

# Validation on simulated data (true parameters)

MLE_SIM_A = 0.1                       # Mean reversion speed
MLE_SIM_VOL = 0.005                   # Volatility
MLE_SIM_RISK_PRICE = 0.3              # Market price of risk
MLE_SIM_ERROR_STD = 2e-4              # Error std (2 bp)
MLE_SIM_SEED = 123
MLE_SIM_N_SEEDS = 20                  # Simulated histories

# Residual diagnostics

MLE_LJUNG_BOX_LAGS = 10               # Lags of the Ljung-Box test

# Output folder for figures

MLE_RESULTS_DIR = Path(__file__).parent / "results" / "estimation"


# ---------- Run ---------- #

RUN_VASICEK = False                   # Vasicek figures
RUN_HULL_WHITE = False                # Hull-White figures
RUN_ESTIMATION = True                 # Maximum likelihood estimation
RUN_VALIDATION = True                 # Estimation on simulated data
RUN_DIAGNOSTICS = True                # Conditioning, errors vs daily changes, residual tests
SHOW_FIGURES = False                  # Open the figures (False: saved in results/ only)