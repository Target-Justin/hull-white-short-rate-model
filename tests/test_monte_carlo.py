import numpy as np
import pytest

from src.utils.monte_carlo import compute_mc_zero_coupon, compute_mc_zero_coupon_rate


# Constant short rate paths: the only case where the Monte Carlo result is
# known exactly (any rate, horizon and number of steps would do)
C = 0.03                              # Constant short rate
T = 10                                # Horizon years
N_STEPS = 100                         # N time steps
N_PATHS = 5                           # N paths (all identical)


@pytest.fixture
def constant_paths() -> np.ndarray:
    """Paths of a constant short rate C, of shape (N_PATHS, N_STEPS + 1)."""

    return np.full((N_PATHS, N_STEPS + 1), C)


def test_constant_short_rate(constant_paths):
    """
    With a constant short rate C on every path, P(0, t) = exp(-C t), the
    zero-coupon rate is C at every maturity and the standard errors are 0.
    """

    price, se_price = compute_mc_zero_coupon(r=constant_paths, dt=T / N_STEPS)
    t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=constant_paths, dt=T / N_STEPS)

    assert price[0] == 1
    assert np.allclose(price, np.exp(-C * np.linspace(0, T, N_STEPS + 1)))
    assert np.allclose(zc_rate, C)
    assert np.allclose(se_price, 0) and np.allclose(se_rate, 0)


def test_rate_grid_excludes_zero(constant_paths):
    """The rate grid starts after t = 0 and has one point less than the paths."""

    t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=constant_paths, dt=T / N_STEPS)

    assert t[0] == pytest.approx(T / N_STEPS)
    assert t[-1] == pytest.approx(T)
    assert len(t) == len(zc_rate) == len(se_rate) == N_STEPS
