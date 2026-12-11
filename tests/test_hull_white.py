import numpy as np
import pytest

from config import HW_SEED
from src.curves.nss_curve import compute_forward, compute_zero_coupon_rate
from src.hull_white.hull_white import compute_theta, simulate_hull_white
from src.utils.monte_carlo import compute_mc_zero_coupon_rate


# ---------- Simulation settings ---------- #

BP = 1e-4                             # 1 basis point, in decimal

A_TEST = 0.1                          # Mean reversion speed of the tests
VOL_TEST = 0.01                       # Volatility of the tests
T_TEST = 10                           # Horizon years
N_STEPS_TEST = 500                    # N time steps (50 per year, as in config.py)
N_PATHS_TEST = 5000                   # N paths (half of config.py, to keep the tests fast)

# ---------- Tolerances ---------- #

# Euler bias measured with vol = 0 and 50 steps per year: about 1.5 bp on
# the ECB AAA curve of 2026-12-09 (1.2 bp on the €STR curve), hence 2 bp
# with a margin
EULER_BIAS_BP = 2
# Euler is a first-order scheme: halving the step halves the error, the
# ratio of the errors being 2 up to this relative tolerance
EULER_RATIO_TOLERANCE = 0.1
# Monte Carlo noise: 3 standard errors cover more than 99% of a normal error
N_SE = 3


def max_gap_to_forward_bp(nss_parameters: tuple, n_steps: int) -> float:
    """
    Maximum gap (in bp) between the Hull-White short rate simulated with
    vol = 0 and the initial forward curve f(0, t), from 0 to T_TEST.
    """

    r = simulate_hull_white(*nss_parameters, a=A_TEST, vol=0.0, T=T_TEST, n_steps=n_steps, n_paths=1, seed=HW_SEED)
    forward = compute_forward(*nss_parameters, t=np.linspace(0, T_TEST, n_steps + 1))
    return np.max(np.abs(r[0] - forward)) / BP


# ---------- theta and simulation ---------- #

@pytest.mark.parametrize("a", [0.0, -0.1])
def test_theta_rejects_non_positive_a(ecb_parameters, a):
    """theta(t) divides by 2a: a must be strictly positive."""

    with pytest.raises(ValueError, match="a must be strictly positive"):
        compute_theta(*ecb_parameters, a=a, vol=VOL_TEST, t=1.0)


def test_simulation_shape_and_start(ecb_parameters):
    """The paths have shape (n_paths, n_steps + 1) and start at f(0, 0)."""

    n_paths, n_steps = 20, 50
    r = simulate_hull_white(*ecb_parameters, a=A_TEST, vol=VOL_TEST, T=T_TEST, n_steps=n_steps, n_paths=n_paths, seed=HW_SEED)
    assert r.shape == (n_paths, n_steps + 1)
    assert np.allclose(r[:, 0], compute_forward(*ecb_parameters, t=0.0))


# ---------- vol = 0: the short rate follows the forward curve ---------- #

def test_zero_volatility_paths_are_identical(ecb_parameters):
    """Without volatility, all the paths are the same."""

    r = simulate_hull_white(*ecb_parameters, a=A_TEST, vol=0.0, T=T_TEST, n_steps=N_STEPS_TEST, n_paths=5, seed=HW_SEED)
    assert np.allclose(r, r[0])


def test_zero_volatility_follows_forward(ecb_parameters):
    """Without volatility, r(t) = f(0, t) up to the Euler bias."""

    assert max_gap_to_forward_bp(ecb_parameters, n_steps=N_STEPS_TEST) < EULER_BIAS_BP


def test_euler_error_is_first_order(ecb_parameters):
    """Halving the time step halves the gap to the forward curve (Euler, order 1)."""

    ratio = (max_gap_to_forward_bp(ecb_parameters, n_steps=N_STEPS_TEST // 2)
             / max_gap_to_forward_bp(ecb_parameters, n_steps=N_STEPS_TEST))
    assert ratio == pytest.approx(2, rel=EULER_RATIO_TOLERANCE)


# ---------- Monte Carlo: the model fits the initial curve ---------- #

@pytest.mark.parametrize("a, vol", [(0.05, 0.01), (0.1, 0.01), (0.5, 0.02)])
def test_monte_carlo_fits_initial_curve(ecb_parameters, a, vol):
    """
    The Monte Carlo zero-coupon rates match the initial NSS rates for any a
    and vol: the gap stays within N_SE standard errors plus the Euler bias.
    """

    r = simulate_hull_white(*ecb_parameters, a=a, vol=vol, T=T_TEST, n_steps=N_STEPS_TEST, n_paths=N_PATHS_TEST, seed=HW_SEED)
    t, zc_rate, se_rate = compute_mc_zero_coupon_rate(r=r, dt=T_TEST / N_STEPS_TEST)
    gap = np.abs(zc_rate - compute_zero_coupon_rate(*ecb_parameters, t=t))
    assert np.all(gap <= N_SE * se_rate + EULER_BIAS_BP * BP)
