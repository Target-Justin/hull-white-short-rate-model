import numpy as np
import pandas as pd
import pytest

from config import (HW_ECB_DIR, HW_ECB_FILES, HW_SEED, MLE_TENORS, MLE_START, MLE_END, MLE_DT, MLE_A0, MLE_VOL0,
                    MLE_RISK_PRICE0, MLE_OPTIONS, MLE_SIM_A, MLE_SIM_VOL, MLE_SIM_RISK_PRICE, MLE_SIM_ERROR_STD, MLE_SIM_SEED,
                    MLE_HESSIAN_STEPS, MLE_CONFIDENCE)
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.curves.nss_curve import compute_forward, compute_zero_coupon_rate
from src.estimation.estimation import (compute_b_tau, compute_a_tau, compute_short_rate_moments, compute_h_matrix,
                                       compute_b_tilde, infer_short_rate, compute_log_likelihood, estimate_parameters,
                                       compute_hessian, compute_confidence_intervals, compute_standardized_residuals)
from src.estimation.validation import simulate_market_yields
from src.hull_white.hull_white import simulate_hull_white


# ---------- Settings ---------- #

TENORS = np.array(MLE_TENORS)
A_TEST = 0.05                         # Mean reversion speed
VOL_TEST = 0.005                      # Volatility
RISK_PRICE_TEST = -0.3                # Market price of risk
N_PATHS_TEST = 100000                 # Paths for the moments check
N_SE = 3                              # Standard errors for Monte Carlo checks


@pytest.fixture(scope="module")
def market_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Market yields and NSS parameters of the ECB AAA curve over the estimation window."""

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    return compute_market_yields(ecb_history, MLE_TENORS, MLE_START, MLE_END)


# ---------- a(tau) and b(tau) ---------- #

def test_b_tau_between_0_and_1():
    """b(tau) tends to 1 for short tenors and decreases with the tenor."""

    b_tau = compute_b_tau(a=A_TEST, tenors=TENORS)
    assert compute_b_tau(a=A_TEST, tenors=np.array([1e-8]))[0] == pytest.approx(1)
    assert np.all((b_tau > 0) & (b_tau < 1)) and np.all(np.diff(b_tau) < 0)


@pytest.mark.parametrize("a, vol", [(0.05, 0.005), (0.5, 0.02)])
def test_model_fits_curve_at_calibration(ecb_parameters, a, vol):
    """With dt close to 0, a(tau) + b(tau) f(0, 0) gives back the curve, for any a and vol."""

    a_tau = compute_a_tau(parameters=ecb_parameters, a=a, vol=vol, tenors=TENORS, dt=1e-8)
    model = a_tau + compute_b_tau(a=a, tenors=TENORS) * compute_forward(*ecb_parameters, t=0.0)
    assert np.allclose(model, compute_zero_coupon_rate(*ecb_parameters, t=TENORS), rtol=0, atol=1e-9)


# ---------- Short rate moments ---------- #

def test_moments_small_dt(ecb_parameters):
    """For small dt: mean = f(0, dt) + risk_price vol dt and variance = vol^2 dt."""

    dt = 1e-6
    mean, variance = compute_short_rate_moments(parameters=ecb_parameters, a=A_TEST, vol=VOL_TEST,
                                                risk_price=RISK_PRICE_TEST, dt=dt)
    assert mean == pytest.approx(compute_forward(*ecb_parameters, t=dt) + RISK_PRICE_TEST * VOL_TEST * dt, abs=1e-12)
    assert variance == pytest.approx(VOL_TEST**2 * dt, rel=1e-6)


def test_moments_match_simulation(ecb_parameters):
    """Without risk price, the moments match a one-day Hull-White simulation."""

    mean, variance = compute_short_rate_moments(parameters=ecb_parameters, a=A_TEST, vol=VOL_TEST, risk_price=0.0, dt=MLE_DT)
    r = simulate_hull_white(*ecb_parameters, a=A_TEST, vol=VOL_TEST, T=MLE_DT, n_steps=50,
                            n_paths=N_PATHS_TEST, seed=HW_SEED)[:, -1]
    assert abs(r.mean() - mean) < N_SE * r.std() / np.sqrt(N_PATHS_TEST)
    assert r.var(ddof=1) == pytest.approx(variance, rel=N_SE * np.sqrt(2 / N_PATHS_TEST))


# ---------- H matrix and inference ---------- #

def test_h_matrix_structure():
    """b(tau) in the first column, an identity block, a last row of 1 / sqrt(n - 1)."""

    b_tau = compute_b_tau(a=A_TEST, tenors=TENORS)
    h_matrix = compute_h_matrix(b_tau=b_tau)
    n = len(TENORS)
    assert np.allclose(h_matrix[:, 0], b_tau)
    assert np.allclose(h_matrix[:n - 1, 1:], np.eye(n - 1))
    assert np.allclose(h_matrix[n - 1, 1:], 1 / np.sqrt(n - 1))


@pytest.mark.parametrize("a", [0.01, 0.05, 0.5])
def test_determinant_equals_b_tilde(a):
    """|det H| = |b_tilde|, the Jacobian of the likelihood (the sign depends on the number of tenors)."""

    b_tau = compute_b_tau(a=a, tenors=TENORS)
    assert abs(np.linalg.det(compute_h_matrix(b_tau=b_tau))) == pytest.approx(abs(compute_b_tilde(b_tau=b_tau)))


def test_inference_round_trip():
    """Yields built from a known short rate and errors give them back."""

    rng = np.random.default_rng(HW_SEED)
    h_matrix = compute_h_matrix(b_tau=compute_b_tau(a=A_TEST, tenors=TENORS))
    a_tau = rng.normal(0.02, 0.01, len(TENORS))
    r, errors = 0.02, rng.normal(0, 1e-4, len(TENORS) - 1)
    r_hat, errors_hat = infer_short_rate(yields=a_tau + h_matrix @ np.r_[r, errors], a_tau=a_tau, h_matrix=h_matrix)
    assert r_hat == pytest.approx(r, abs=1e-14)
    assert np.allclose(errors_hat, errors, rtol=0, atol=1e-14)


# ---------- Likelihood and estimation (ECB data) ---------- #

def test_log_likelihood_peaks_in_vol(market_data):
    """The likelihood is finite and higher around vol = 0.005 than far from it."""

    market_yields, curve_parameters = market_data
    values = [compute_log_likelihood(a=A_TEST, vol=vol, risk_price=0.0, market_yields=market_yields,
                                     curve_parameters=curve_parameters, tenors=TENORS, dt=MLE_DT)
              for vol in [0.001, 0.005, 0.05]]
    assert np.all(np.isfinite(values))
    assert values[1] > values[0] and values[1] > values[2]


def test_estimation_on_ecb_data(market_data):
    """The estimates have the orders of magnitude of the paper (a about 0.07, vol about 0.5%)."""

    market_yields, curve_parameters = market_data
    (a, vol, _), _ = estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters, tenors=TENORS,
                                         dt=MLE_DT, initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)
    assert 0.02 < a < 0.2 and 0.002 < vol < 0.01


def test_estimation_warns_without_convergence(market_data):
    """Stopping Nelder-Mead too early raises a warning, not an error."""

    market_yields, curve_parameters = market_data
    with pytest.warns(UserWarning, match="did not converge"):
        estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters, tenors=TENORS, dt=MLE_DT,
                            initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options={"maxiter": 5})


# ---------- Validation on simulated data ---------- #

@pytest.fixture(scope="module")
def simulated_yields(market_data) -> pd.DataFrame:
    """Yields simulated with the true parameters of config.py, from the ECB curves of the previous days."""

    _, curve_parameters = market_data
    return simulate_market_yields(curve_parameters=curve_parameters, tenors=TENORS, dt=MLE_DT, a=MLE_SIM_A, vol=MLE_SIM_VOL,
                                  risk_price=MLE_SIM_RISK_PRICE, error_std=MLE_SIM_ERROR_STD, seed=MLE_SIM_SEED)


def test_simulated_yields_shape(market_data, simulated_yields):
    """Same dates and tenors as the market yields, no missing value."""

    market_yields, _ = market_data
    assert simulated_yields.index.equals(market_yields.index)
    assert list(simulated_yields.columns) == list(market_yields.columns)
    assert not simulated_yields.isna().any().any()


def test_estimation_recovers_simulated_parameters(market_data, simulated_yields):
    """On simulated yields, the estimates of a and vol are close to the true values (risk price too imprecise to test)."""

    _, curve_parameters = market_data
    (a, vol, _), _ = estimate_parameters(market_yields=simulated_yields, curve_parameters=curve_parameters, tenors=TENORS,
                                         dt=MLE_DT, initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)
    assert a == pytest.approx(MLE_SIM_A, abs=0.05)
    assert vol == pytest.approx(MLE_SIM_VOL, rel=0.1)


# ---------- Hessian and confidence intervals ---------- #

def test_hessian_of_quadratic():
    """The Hessian of a quadratic function is found exactly, wherever it is evaluated."""

    def quadratic(x: np.ndarray) -> float:
        return -x[0]**2 - 3 * x[0] * x[1] - 5 * x[1]**2 - x[2]**2

    expected = np.array([[-2, -3, 0], [-3, -10, 0], [0, 0, -2]])
    hessian = compute_hessian(function=quadratic, x=np.array([1.0, 2.0, 3.0]), steps=(1e-3, 1e-3, 1e-3))
    assert np.allclose(hessian, expected, rtol=0, atol=1e-6)
    assert np.allclose(hessian, hessian.T)


@pytest.fixture(scope="module")
def ecb_estimates(market_data) -> np.ndarray:
    """Maximum likelihood estimates on the ECB data."""

    market_yields, curve_parameters = market_data
    estimates, _ = estimate_parameters(market_yields=market_yields, curve_parameters=curve_parameters, tenors=TENORS,
                                       dt=MLE_DT, initial_guess=(MLE_A0, MLE_VOL0, MLE_RISK_PRICE0), options=MLE_OPTIONS)
    return estimates


def test_confidence_intervals_contain_estimates(market_data, ecb_estimates):
    """Positive standard errors, and each interval contains its estimate."""

    market_yields, curve_parameters = market_data
    standard_errors, lower, upper = compute_confidence_intervals(estimates=ecb_estimates, market_yields=market_yields,
                                                                 curve_parameters=curve_parameters, tenors=TENORS, dt=MLE_DT,
                                                                 steps=MLE_HESSIAN_STEPS, confidence=MLE_CONFIDENCE)
    assert np.all(standard_errors > 0)
    assert np.all((lower < ecb_estimates) & (ecb_estimates < upper))


def test_standard_errors_stable_in_steps(market_data, ecb_estimates):
    """Doubling the finite difference steps barely changes the standard errors."""

    market_yields, curve_parameters = market_data
    standard_errors = [compute_confidence_intervals(estimates=ecb_estimates, market_yields=market_yields,
                                                    curve_parameters=curve_parameters, tenors=TENORS, dt=MLE_DT,
                                                    steps=tuple(factor * step for step in MLE_HESSIAN_STEPS),
                                                    confidence=MLE_CONFIDENCE)[0]
                       for factor in (1, 2)]
    assert np.allclose(standard_errors[0], standard_errors[1], rtol=0.05)


def test_standardized_residuals():
    """(short rate - mean) / sqrt(variance), day by day."""

    history = pd.DataFrame({"short_rate": [0.03, 0.01], "mean": [0.02, 0.02], "variance": [1e-4, 4e-4]})

    residuals = compute_standardized_residuals(history=history)

    assert np.allclose(residuals, [1.0, -0.5])
