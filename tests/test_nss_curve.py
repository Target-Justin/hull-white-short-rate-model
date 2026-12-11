import numpy as np
import pytest

from src.curves.nss_curve import compute_forward, compute_forward_derivative, compute_zero_coupon_rate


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


# ---------- Forward, derivative and zero-coupon rate ---------- #

def test_forward_at_zero_is_short_rate(ecb_parameters):
    """f(0, 0) equals the short rate beta1 + beta2."""

    beta1, beta2, *_ = ecb_parameters
    assert compute_forward(*ecb_parameters, t=0.0) == pytest.approx(beta1 + beta2, abs=ROUNDING_TOLERANCE)


def test_forward_is_derivative_of_t_times_rate(ecb_parameters):
    """f(0, t) = d/dt [t y(t)], checked with a centred finite difference."""

    t_plus, t_minus = T_GRID + H, T_GRID - H
    finite_difference = (t_plus * compute_zero_coupon_rate(*ecb_parameters, t=t_plus)
                         - t_minus * compute_zero_coupon_rate(*ecb_parameters, t=t_minus)) / (2 * H)
    gap = np.abs(compute_forward(*ecb_parameters, t=T_GRID) - finite_difference)
    assert np.max(gap) < FINITE_DIFFERENCE_TOLERANCE


def test_forward_derivative_matches_finite_difference(ecb_parameters):
    """df(0, t)/dt matches a centred finite difference of f(0, t)."""

    finite_difference = (compute_forward(*ecb_parameters, t=T_GRID + H)
                         - compute_forward(*ecb_parameters, t=T_GRID - H)) / (2 * H)
    gap = np.abs(compute_forward_derivative(*ecb_parameters, t=T_GRID) - finite_difference)
    assert np.max(gap) < FINITE_DIFFERENCE_TOLERANCE


@pytest.mark.parametrize("T", [1.0, 10.0, 30.0])
def test_zero_coupon_rate_is_average_of_forward(ecb_parameters, T):
    """y(T) equals the average of f(0, t) between 0 and T (trapezoidal rule)."""

    t = np.linspace(0, T, N_TRAPEZOID)
    average_forward = np.trapezoid(compute_forward(*ecb_parameters, t=t), t) / T
    assert compute_zero_coupon_rate(*ecb_parameters, t=T) == pytest.approx(average_forward, abs=INTEGRATION_TOLERANCE)


def test_zero_coupon_rate_tends_to_short_rate(ecb_parameters):
    """y(t) tends to the short rate beta1 + beta2 when t tends to 0."""

    beta1, beta2, *_ = ecb_parameters
    assert compute_zero_coupon_rate(*ecb_parameters, t=T_SMALL) == pytest.approx(beta1 + beta2, abs=T_SMALL)


# ---------- Input checks ---------- #

def test_ns_parameters_are_rejected(ecb_parameters):
    """An NS calibration (lambda2 missing) is rejected by every curve function."""

    beta1, beta2, beta3, _, lambda1, _ = ecb_parameters
    for function in (compute_forward, compute_forward_derivative, compute_zero_coupon_rate):
        with pytest.raises(ValueError, match="lambda2 is missing"):
            function(beta1, beta2, beta3, np.nan, lambda1, np.nan, t=1.0)


def test_non_positive_lambda_is_rejected(ecb_parameters):
    """A non-positive lambda is rejected."""

    beta1, beta2, beta3, beta4, _, lambda2 = ecb_parameters
    with pytest.raises(ValueError, match="strictly positive"):
        compute_forward(beta1, beta2, beta3, beta4, -1.0, lambda2, t=1.0)


def test_negative_time_is_rejected(ecb_parameters):
    """A negative date is rejected, for a scalar and for an array."""

    with pytest.raises(ValueError, match="non-negative"):
        compute_forward(*ecb_parameters, t=-0.5)
    with pytest.raises(ValueError, match="non-negative"):
        compute_forward(*ecb_parameters, t=np.array([-1.0, 1.0]))


def test_zero_coupon_rate_rejects_zero_maturity(ecb_parameters):
    """The zero-coupon rate is undefined at t = 0 (0/0)."""

    with pytest.raises(ValueError, match="strictly positive for the zero-coupon rate"):
        compute_zero_coupon_rate(*ecb_parameters, t=np.array([0.0, 1.0]))
