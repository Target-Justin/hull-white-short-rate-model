import pytest

from config import HW_DATA_PATH, HW_CURVE, HW_DATE, HW_MODEL, HW_WEIGHTING, HW_METHOD
from src.curves.nss_curve import load_nss_parameters


@pytest.fixture(scope="session")
def nss_parameters() -> tuple[float, float, float, float, float, float]:
    """
    NSS parameters of the curve selected in config.py, loaded once for the
    whole test session.
    """

    return load_nss_parameters(path=HW_DATA_PATH, curve=HW_CURVE, date=HW_DATE, model=HW_MODEL,
                               weighting=HW_WEIGHTING, method=HW_METHOD)
