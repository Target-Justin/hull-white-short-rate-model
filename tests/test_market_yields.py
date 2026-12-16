import numpy as np
import pandas as pd
import pytest

from config import HW_ECB_DIR, HW_ECB_FILES, MLE_TENORS, MLE_START, MLE_END
from src.curves.load_parameters import load_ecb_history
from src.curves.market_yields import compute_market_yields
from src.curves.nss_curve import compute_zero_coupon_rate


@pytest.fixture(scope="module")
def market_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Market yields and NSS parameters of the ECB AAA curve over the estimation window."""

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    return compute_market_yields(ecb_history, MLE_TENORS, MLE_START, MLE_END)


def test_dates_are_inclusive():
    """start and end are kept, dates outside are dropped."""

    dates = pd.to_datetime(["2024-12-06", "2024-12-09", "2024-12-10", "2026-12-09", "2026-12-10"])
    curve_history = pd.DataFrame({"Date": dates, "Beta1": 0.03, "Beta2": -0.01, "Beta3": 0.01, "Beta4": 0.005,
                                  "Lambda1": 2.0, "Lambda2": 8.0})
    market_yields, _ = compute_market_yields(curve_history, [1, 10], "2024-12-09", "2026-12-09")
    assert list(market_yields.index) == list(dates[1:4])


def test_shape_and_index(market_data):
    """One column per tenor, the same dates for yields and parameters, no missing value."""

    market_yields, curve_parameters = market_data
    assert list(market_yields.columns) == MLE_TENORS
    assert market_yields.index.equals(curve_parameters.index)
    assert not market_yields.isna().any().any()
    assert market_yields.index.is_unique and market_yields.index.is_monotonic_increasing


def test_rows_match_curve(market_data):
    """Each row is the NSS zero-coupon curve of its date at the tenors."""

    market_yields, curve_parameters = market_data
    for k in [0, len(market_yields) // 2, -1]:
        expected = compute_zero_coupon_rate(*curve_parameters.iloc[k], t=np.array(MLE_TENORS))
        assert np.allclose(market_yields.iloc[k], expected)


def test_yields_are_plausible(market_data):
    """Rates in decimal, between -1% and 6%."""

    market_yields, _ = market_data
    assert market_yields.min().min() > -0.01 and market_yields.max().max() < 0.06
