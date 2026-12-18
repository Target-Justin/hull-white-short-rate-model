import numpy as np
import pytest

from config import HW_ECB_DIR, HW_ECB_FILES, MLE_START, MLE_END, MLE_DT
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.estimation.diagnostics import compute_covariance_diagnostics, compute_error_diagnostics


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
