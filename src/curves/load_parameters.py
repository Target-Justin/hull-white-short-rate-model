import pandas as pd

from pathlib import Path


def load_ois_parameters(path: Path, curve: str, date: str, model: str, weighting: str, method: str) -> tuple[float, float, float, float, float, float]:
    """
    Load the parameters of one calibrated curve from the NSS project results.

    Reads the parameters file (ois_parameters_all.csv, one row per curve,
    date, model, weighting and method), keeps the only row matching the five
    criteria and converts the betas from % to decimal. The lambdas are kept
    in years.

    Args:
        path: Path of the parameters file.
        curve: Curve name ("ESTR" or "SOFR").
        date: Evaluation date ("YYYY-MM-DD").
        model: "nss" or "ns" (an NS row has no beta4 and lambda2, so the
            curve functions reject it).
        weighting: "weighted" or "unweighted".
        method: Calibration method ("TwoStep" or "Scipy").

    Returns:
        Tuple (beta1, beta2, beta3, beta4, lambda1, lambda2), the betas in
        decimal, in the order expected by the curve functions.

    Raises:
        ValueError: If the criteria do not match exactly one row.
    """

    nss_ois_parameters = pd.read_csv(path)
    nss_ois_parameters = nss_ois_parameters[(nss_ois_parameters["Curve"] == curve) & (nss_ois_parameters["Date"] == date)
                                            & (nss_ois_parameters["Model"] == model) & (nss_ois_parameters["Weighting"] == weighting)
                                            & (nss_ois_parameters["Method"] == method)]
    if nss_ois_parameters.shape[0] != 1:
        raise ValueError(f"Expected exactly 1 row in {path}, got {nss_ois_parameters.shape[0]} for Curve={curve}, Date={date}, Model={model}, Weighting={weighting}, Method={method}")
    nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4"]] = nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4"]] / 100
    beta1, beta2, beta3, beta4, lambda1, lambda2 = nss_ois_parameters[["Beta1", "Beta2", "Beta3", "Beta4", "Lambda1", "Lambda2"]].iloc[0]
    return beta1, beta2, beta3, beta4, lambda1, lambda2


def load_ecb_history(ecb_dir: Path, ecb_files: dict[str, str]) -> pd.DataFrame:
    """
    Load the full history of the ECB AAA yield curve parameters.

    Reads the six ECB files (one Svensson parameter per file, one row per
    business day), aligns them on the date and keeps only the dates present
    in every file. The columns are renamed to the notation of the curve
    functions (ECB beta0 to beta3 become Beta1 to Beta4, tau1 and tau2
    become Lambda1 and Lambda2). The betas are converted from % to decimal,
    the lambdas are kept in years.

    Args:
        ecb_dir: Folder containing the ECB files.
        ecb_files: Mapping from each file name to its column name
            (e.g. {"aaa_beta0.csv": "Beta1", ...}).

    Returns:
        DataFrame with one row per date and the columns Date (datetime),
        Beta1, Beta2, Beta3, Beta4 (decimal), Lambda1 and Lambda2 (years).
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
    """
    Load the parameters of the ECB AAA yield curve at one date.

    Loads the full history with load_ecb_history and keeps the row of the
    requested date. The ECB publishes no curve on weekends and TARGET
    holidays, so these dates are rejected.

    Args:
        ecb_dir: Folder containing the ECB files.
        ecb_files: Mapping from each file name to its column name.
        date: Curve date ("YYYY-MM-DD").

    Returns:
        Tuple (beta1, beta2, beta3, beta4, lambda1, lambda2), the betas in
        decimal, in the order expected by the curve functions.

    Raises:
        ValueError: If the date does not match exactly one row.
    """

    ecb_history = load_ecb_history(ecb_dir=ecb_dir, ecb_files=ecb_files)
    ecb_history = ecb_history[ecb_history["Date"] == pd.Timestamp(date)]

    n = ecb_history.shape[0]
    if n != 1:
        raise ValueError(f"Expected exactly 1 row in {ecb_dir}, got {n} for Date={date} (no ECB curve on weekends and TARGET holidays)")

    beta1, beta2, beta3, beta4, lambda1, lambda2 = ecb_history[["Beta1", "Beta2", "Beta3", "Beta4", "Lambda1", "Lambda2"]].iloc[0]
    return beta1, beta2, beta3, beta4, lambda1, lambda2