import numpy as np
import pytest

from config import HW_DATA_PATH, HW_CURVE, HW_WEIGHTING, HW_METHOD
from src.curves.nss_curve import (compute_forward, compute_forward_derivative, compute_zero_coupon_rate,
                                  load_nss_parameters)


# ---------- Numerical settings and tolerances ---------- #

# Maturities used by the finite difference tests (in years)
T_GRID = np.linspace(0.5, 50, 200)
# Step of the centred finite differences (in years)
H = 1e-5
# Centred finite differences: truncation error in H^2 (~1e-10) and rounding
# error in eps / H (~1e-11), hence a tolerance with a margin of 100
FINITE_DIFFERENCE_TOLERANCE = 1e-8
# Number of points of the trapezoidal rule, error in (T / N)^2, negligible
N_TRAPEZOID = 100001
# The trapezoidal average must match the closed form up to this tolerance
INTEGRATION_TOLERANCE = 1e-10
# f(0, 0) = beta1 + beta2 is exact, up to floating point rounding
ROUNDING_TOLERANCE = 1e-14
# y(t) at t = T_SMALL is the short rate up to a term in T_SMALL
T_SMALL = 1e-8


# ---------- Loading ---------- #

def test_load_returns_six_floats(nss_parameters):
    """The parameters are returned as six numbers, not as pandas objects."""

    assert len(nss_parameters) == 6
    assert all(isinstance(parameter, float) for parameter in nss_parameters)


def test_load_converts_betas_to_decimal(nss_parameters):
    """The betas are in decimal: a rate level of a few % gives |beta1| < 1."""

    beta1, beta2, *_ = nss_parameters
    assert abs(beta1) < 1 and abs(beta2) < 1


def test_load_rejects_unknown_date():
    """A date absent from the file raises a clear error."""

    with pytest.raises(ValueError, match="Expected exactly 1 row"):
        load_nss_parameters(path=HW_DATA_PATH, curve=HW_CURVE, date="1900-01-01", model="nss",
                            weighting=HW_WEIGHTING, method=HW_METHOD)


# ---------- Forward, derivative and zero-coupon rate ---------- #

def test_forward_at_zero_is_short_rate(nss_parameters):
    """f(0, 0) equals the short rate beta1 + beta2."""

    beta1, beta2, *_ = nss_parameters
    assert compute_forward(*nss_parameters, t=0.0) == pytest.approx(beta1 + beta2, abs=ROUNDING_TOLERANCE)


def test_forward_is_derivative_of_t_times_rate(nss_parameters):
    """f(0, t) = d/dt [t y(t)], checked with a centred finite difference."""

    t_plus, t_minus = T_GRID + H, T_GRID - H
    finite_difference = (t_plus * compute_zero_coupon_rate(*nss_parameters, t=t_plus)
                         - t_minus * compute_zero_coupon_rate(*nss_parameters, t=t_minus)) / (2 * H)
    gap = np.abs(compute_forward(*nss_parameters, t=T_GRID) - finite_difference)
    assert np.max(gap) < FINITE_DIFFERENCE_TOLERANCE


def test_forward_derivative_matches_finite_difference(nss_parameters):
    """df(0, t)/dt matches a centred finite difference of f(0, t)."""

    finite_difference = (compute_forward(*nss_parameters, t=T_GRID + H)
                         - compute_forward(*nss_parameters, t=T_GRID - H)) / (2 * H)
    gap = np.abs(compute_forward_derivative(*nss_parameters, t=T_GRID) - finite_difference)
    assert np.max(gap) < FINITE_DIFFERENCE_TOLERANCE


@pytest.mark.parametrize("T", [1.0, 10.0, 30.0])
def test_zero_coupon_rate_is_average_of_forward(nss_parameters, T):
    """y(T) equals the average of f(0, t) between 0 and T (trapezoidal rule)."""

    t = np.linspace(0, T, N_TRAPEZOID)
    average_forward = np.trapezoid(compute_forward(*nss_parameters, t=t), t) / T
    assert compute_zero_coupon_rate(*nss_parameters, t=T) == pytest.approx(average_forward, abs=INTEGRATION_TOLERANCE)


def test_zero_coupon_rate_tends_to_short_rate(nss_parameters):
    """y(t) tends to the short rate beta1 + beta2 when t tends to 0."""

    beta1, beta2, *_ = nss_parameters
    assert compute_zero_coupon_rate(*nss_parameters, t=T_SMALL) == pytest.approx(beta1 + beta2, abs=T_SMALL)


# ---------- Input checks ---------- #

def test_ns_parameters_are_rejected(nss_parameters):
    """An NS calibration (lambda2 missing) is rejected by every curve function."""

    beta1, beta2, beta3, _, lambda1, _ = nss_parameters
    for function in (compute_forward, compute_forward_derivative, compute_zero_coupon_rate):
        with pytest.raises(ValueError, match="lambda2 is missing"):
            function(beta1, beta2, beta3, np.nan, lambda1, np.nan, t=1.0)


def test_non_positive_lambda_is_rejected(nss_parameters):
    """A non-positive lambda is rejected."""

    beta1, beta2, beta3, beta4, _, lambda2 = nss_parameters
    with pytest.raises(ValueError, match="strictly positive"):
        compute_forward(beta1, beta2, beta3, beta4, -1.0, lambda2, t=1.0)


def test_negative_time_is_rejected(nss_parameters):
    """A negative date is rejected, for a scalar and for an array."""

    with pytest.raises(ValueError, match="non-negative"):
        compute_forward(*nss_parameters, t=-0.5)
    with pytest.raises(ValueError, match="non-negative"):
        compute_forward(*nss_parameters, t=np.array([-1.0, 1.0]))


def test_zero_coupon_rate_rejects_zero_maturity(nss_parameters):
    """The zero-coupon rate is undefined at t = 0 (0/0)."""

    with pytest.raises(ValueError, match="strictly positive for the zero-coupon rate"):
        compute_zero_coupon_rate(*nss_parameters, t=np.array([0.0, 1.0]))
