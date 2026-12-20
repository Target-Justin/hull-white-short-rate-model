import numpy as np
import pandas as pd
import pytest

from config import HW_ECB_DIR, HW_ECB_FILES, MLE_START, MLE_END, MLE_DT
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.estimation import infer_history
from src.estimation.diagnostics import (compute_covariance_diagnostics, compute_error_diagnostics, compare_errors_to_daily_changes,
                                       compute_residual_statistics)


ESTIMATES = np.array([0.1401, 0.00463, 0.0418])
TENORS = np.array([0.25, 1, 2, 5, 10, 15])
TENORS_FULL = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 10, 15])


def test_independent_errors():
    """Two independent errors with std 1 and 0.01: condition number 1e4, smallest direction 0.01."""

    rng = np.random.default_rng(0)
    errors = rng.normal(0, 1, size=(10_000, 2))
    errors[:, 1] *= 0.01

    condition_number, smallest_std = compute_covariance_diagnostics(errors=errors)

    assert condition_number == pytest.approx(1e4, rel=0.05)
    assert smallest_std == pytest.approx(0.01, rel=0.05)


def test_identical_errors_are_singular():
    """Two identical errors: the covariance is singular and nothing moves in the smallest direction."""

    rng = np.random.default_rng(0)
    column = rng.normal(0, 1, size=(10_000, 1))
    errors = np.hstack([column, column])

    condition_number, smallest_std = compute_covariance_diagnostics(errors=errors)

    assert condition_number > 1e12
    assert smallest_std < 1e-6


def test_scale_invariance():
    """Multiplying the errors by a constant leaves the condition number unchanged and scales the smallest direction."""

    rng = np.random.default_rng(0)
    errors = rng.normal(0, 1, size=(1_000, 3))

    condition_number, smallest_std = compute_covariance_diagnostics(errors=errors)
    scaled_condition_number, scaled_smallest_std = compute_covariance_diagnostics(errors=1e-4 * errors)

    assert scaled_condition_number == pytest.approx(condition_number, rel=1e-8)
    assert scaled_smallest_std == pytest.approx(1e-4 * smallest_std, rel=1e-8)


def test_more_tenors_worsen_conditioning():
    """On the ECB curves, the 11 tenors give a far worse conditioned covariance than the 6 tenors."""

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    results = []
    for tenors in (TENORS, TENORS_FULL):
        market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=tenors,
                                                                start=MLE_START, end=MLE_END)
        results.append(compute_error_diagnostics(estimates=ESTIMATES, market_yields=market_yields,
                                                 curve_parameters=curve_parameters, tenors=tenors, dt=MLE_DT))
    (condition_6, _), (condition_11, _) = results

    assert condition_6 < 1e4
    assert condition_11 > 1e10


@pytest.fixture
def toy_yields():
    """Random walk of 6 yields over 101 days, with daily changes of 1 to 6 bp depending on the tenor."""

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2025-01-01", periods=101)
    changes = rng.normal(0, 1e-4, size=(100, 6)) * np.arange(1, 7)
    yields = 0.02 + np.vstack([np.zeros((1, 6)), np.cumsum(changes, axis=0)])
    return pd.DataFrame(yields, index=dates, columns=TENORS)


def test_ratio_is_one_when_errors_are_the_daily_changes(toy_yields):
    """If the model only predicted 'tomorrow = today', its errors would be the daily changes: ratio 1."""

    errors = toy_yields.diff().dropna().iloc[:, :-1]

    ratio = compare_errors_to_daily_changes(errors=errors, market_yields=toy_yields)

    assert list(ratio.index) == list(TENORS[:-1])
    assert np.allclose(ratio["ratio"], 1.0)
    assert np.allclose(ratio["error_std"], ratio["change_std"])


def test_ratio_scales_with_the_errors(toy_yields):
    """Halving the errors halves the ratio, and leaves the daily changes unchanged."""

    errors = toy_yields.diff().dropna().iloc[:, :-1]

    ratio = compare_errors_to_daily_changes(errors=errors, market_yields=toy_yields)
    half_ratio = compare_errors_to_daily_changes(errors=0.5 * errors, market_yields=toy_yields)

    assert np.allclose(half_ratio["ratio"], 0.5 * ratio["ratio"])
    assert np.allclose(half_ratio["change_std"], ratio["change_std"])


def test_ratio_below_one_on_ecb_curves():
    """On the ECB curves, Hull-White explains part of the daily moves: its errors are smaller than the daily changes."""

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    market_yields, curve_parameters = compute_market_yields(curve_history=ecb_history, tenors=TENORS,
                                                            start=MLE_START, end=MLE_END)
    _, errors = infer_history(estimates=ESTIMATES, market_yields=market_yields, curve_parameters=curve_parameters,
                              tenors=TENORS, dt=MLE_DT)

    ratio = compare_errors_to_daily_changes(errors=errors, market_yields=market_yields)

    assert errors.index.equals(market_yields.diff().dropna().index)
    assert (ratio["ratio"] > 0).all()
    assert (ratio["ratio"] < 1).all()


def test_white_noise_statistics():
    """Gaussian white noise: no skewness, no excess kurtosis, no autocorrelation, and no test rejects."""

    rng = np.random.default_rng(0)

    stats = compute_residual_statistics(series=pd.Series(rng.normal(0, 1, 5_000)), lags=10)

    assert abs(stats["skewness"]) < 0.1
    assert abs(stats["excess_kurtosis"]) < 0.2
    assert abs(stats["autocorrelation"]) < 0.05
    assert stats["jarque_bera_pvalue"] > 0.01
    assert stats["ljung_box_pvalue"] > 0.01


def test_heavy_tails_rejected_by_jarque_bera():
    """Student with 3 degrees of freedom: large excess kurtosis, normality rejected."""

    rng = np.random.default_rng(0)

    stats = compute_residual_statistics(series=pd.Series(rng.standard_t(3, 5_000)), lags=10)

    assert stats["excess_kurtosis"] > 2
    assert stats["jarque_bera_pvalue"] < 1e-6


def test_autocorrelation_rejected_by_ljung_box():
    """AR(1) with coefficient 0.5: lag-1 autocorrelation near 0.5, no autocorrelation rejected."""

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 5_000)
    values = np.zeros(5_000)
    for t in range(1, 5_000):
        values[t] = 0.5 * values[t - 1] + noise[t]

    stats = compute_residual_statistics(series=pd.Series(values), lags=10)

    assert stats["autocorrelation"] == pytest.approx(0.5, abs=0.05)
    assert stats["ljung_box_pvalue"] < 1e-6
