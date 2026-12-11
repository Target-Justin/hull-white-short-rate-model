import pytest

from config import (HW_ECB_DIR, HW_ECB_FILES, HW_ECB_DATE,
                    HW_OIS_PATH, HW_CURVE, HW_OIS_DATE, HW_MODEL, HW_WEIGHTING, HW_METHOD)
from src.curves.load_parameters import load_ecb_parameters, load_ois_parameters


@pytest.fixture(scope="session")
def ecb_parameters() -> tuple[float, float, float, float, float, float]:
    """
    NSS parameters of the ECB AAA curve at HW_ECB_DATE, loaded once for the
    whole test session. Public data: these tests run without Bloomberg data.
    """

    return load_ecb_parameters(ecb_dir=HW_ECB_DIR, ecb_files=HW_ECB_FILES, date=HW_ECB_DATE)


@pytest.fixture(scope="session")
def ois_parameters() -> tuple[float, float, float, float, float, float]:
    """
    NSS parameters of the OIS curve selected in config.py, loaded once for the
    whole test session. The file comes from Bloomberg data and is not
    versioned: the tests using this fixture are skipped when it is missing.
    """

    if not HW_OIS_PATH.exists():
        pytest.skip("Bloomberg OIS file not versioned")
    return load_ois_parameters(path=HW_OIS_PATH, curve=HW_CURVE, date=HW_OIS_DATE, model=HW_MODEL,
                               weighting=HW_WEIGHTING, method=HW_METHOD)
