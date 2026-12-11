import pandas as pd
import pytest

from config import HW_ECB_DIR, HW_ECB_FILES, HW_OIS_PATH, HW_CURVE, HW_WEIGHTING, HW_METHOD
from src.curves.load_parameters import load_ecb_history, load_ecb_parameters, load_ois_parameters


# ---------- OIS (Bloomberg data, skipped when the file is missing) ---------- #

def test_ois_load_returns_six_floats(ois_parameters):
    """The parameters are returned as six numbers, not as pandas objects."""

    assert len(ois_parameters) == 6
    assert all(isinstance(parameter, float) for parameter in ois_parameters)


def test_ois_load_converts_betas_to_decimal(ois_parameters):
    """The betas are in decimal: a rate level of a few % gives |beta1| < 1."""

    beta1, beta2, *_ = ois_parameters
    assert abs(beta1) < 1 and abs(beta2) < 1


@pytest.mark.skipif(not HW_OIS_PATH.exists(), reason="Bloomberg OIS file not versioned")
def test_ois_load_rejects_unknown_date():
    """A date absent from the file raises a clear error."""

    with pytest.raises(ValueError, match="Expected exactly 1 row"):
        load_ois_parameters(path=HW_OIS_PATH, curve=HW_CURVE, date="1900-01-01", model="nss",
                            weighting=HW_WEIGHTING, method=HW_METHOD)


# ---------- ECB (public data) ---------- #

def test_ecb_load_returns_six_floats(ecb_parameters):
    """The parameters are returned as six numbers, not as pandas objects."""

    assert len(ecb_parameters) == 6
    assert all(isinstance(parameter, float) for parameter in ecb_parameters)


def test_ecb_load_converts_betas_to_decimal(ecb_parameters):
    """The betas are in decimal: a rate level of a few % gives |beta1| < 1."""

    beta1, beta2, *_ = ecb_parameters
    assert abs(beta1) < 1 and abs(beta2) < 1


def test_ecb_load_rejects_weekend():
    """The ECB publishes no curve on weekends: a Saturday raises a clear error."""

    with pytest.raises(ValueError, match="Expected exactly 1 row"):
        load_ecb_parameters(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES, date="2026-12-12")


def test_ecb_history_is_clean():
    """
    The history has the columns of the curve functions, no missing value, and
    one row per date in increasing order.
    """

    ecb_history = load_ecb_history(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES)
    assert list(ecb_history.columns) == ["Date", "Beta1", "Beta2", "Beta3", "Beta4", "Lambda1", "Lambda2"]
    assert pd.api.types.is_datetime64_any_dtype(ecb_history["Date"])
    assert not ecb_history.isna().any().any()
    assert ecb_history["Date"].is_unique and ecb_history["Date"].is_monotonic_increasing
