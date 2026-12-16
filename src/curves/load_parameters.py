import pandas as pd

from pathlib import Path


def load_ois_parameters(path: Path, curve: str, date: str, model: str, weighting: str, method: str) -> tuple[float, float, float, float, float, float]:
    """
    Load one NSS calibration from the NSS project results (betas converted to decimal).
    Returns (beta1, beta2, beta3, beta4, lambda1, lambda2). Raises if the criteria do not match exactly one row.
    """

    nss_ois_parameters = pd.read_csv(path)
    nss_ois_parameters = nss_ois_parameters[(nss_ois_parameters["Curve"] == curve) & (nss_ois_parameters["Date"] == date)
                                            & (nss_ois_parameters["Model"] == model) & (nss_ois_parameters["Weighting"] == weighting)
                                            & (nss_ois_parameters["Method"] == method)]
    if nss_ois_parameters.shape[0] != 1:
        raise ValueError(f"Expected exactly 1 row, got {nss_ois_parameters.shape[0]} ({curve}, {date}, {model}, {weighting}, {method})")
    nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4"]] = nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4"]] / 100
    beta1, beta2, beta3, beta4, lambda1, lambda2 = nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4", "Lambda1", "Lambda2"]].iloc[0]
    return beta1, beta2, beta3, beta4, lambda1, lambda2


def load_ecb_history(ecb_dir: Path, ecb_files: dict[str, str]) -> pd.DataFrame:
    """
    Load the daily Svensson parameters of the ECB AAA curve, one row per date.
    ECB beta0-beta3 / tau1-tau2 renamed Beta1-Beta4 / Lambda1-Lambda2, betas in decimal.
    """

    ecb_series = []

    for file, column in ecb_files.items():
        ecb_series.append(pd.read_csv(ecb_dir / file, header=0, names=["Date", "TimePeriod", column],
                                      index_col="Date", usecols=["Date", column]))

    ecb_history = pd.concat(ecb_series, axis=1, join="inner").reset_index()
    ecb_history["Date"] = pd.to_datetime(ecb_history["Date"])
    ecb_history[["Beta1", "Beta2", "Beta3", "Beta4"]] = ecb_history[["Beta1", "Beta2", "Beta3", "Beta4"]] / 100

    return ecb_history


def load_ecb_parameters(ecb_dir: Path, ecb_files: dict[str, str], date: str) -> tuple[float, float, float, float, float, float]:
    """Svensson parameters of the ECB AAA curve at one date (no curve on weekends and TARGET holidays)."""

    ecb_history = load_ecb_history(ecb_dir=ecb_dir, ecb_files=ecb_files)
    ecb_history = ecb_history[ecb_history["Date"] == pd.Timestamp(date)]

    n = ecb_history.shape[0]
    if n != 1:
        raise ValueError(f"Expected exactly 1 row for {date}, got {n} (weekend or holiday?)")

    beta1, beta2, beta3, beta4, lambda1, lambda2 = ecb_history[["Beta1", "Beta2", "Beta3", "Beta4", "Lambda1", "Lambda2"]].iloc[0]
    return beta1, beta2, beta3, beta4, lambda1, lambda2