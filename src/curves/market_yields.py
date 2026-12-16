import numpy as np
import pandas as pd

from src.curves.nss_curve import compute_zero_coupon_rate


def compute_market_yields(curve_history: pd.DataFrame, tenors: list, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Market zero-coupon rates y^M(t) at fixed tenors, for every curve between start and end (included).
    Returns (yields, parameters), both indexed by date: yields has one column per tenor (years),
    parameters the NSS parameters of each curve, needed for the forwards of the previous day.
    """

    start, end = pd.to_datetime(start), pd.to_datetime(end)
    tenors = np.array(tenors)
    curve_history = curve_history[curve_history["Date"].between(start, end)]

    yields = []

    for curve in curve_history.itertuples():

        yields.append(compute_zero_coupon_rate(beta1=curve.Beta1, beta2=curve.Beta2,
                                               beta3=curve.Beta3, beta4=curve.Beta4,
                                               lambda1=curve.Lambda1, lambda2=curve.Lambda2,
                                               t=tenors))

    return pd.DataFrame(yields, index=curve_history["Date"], columns=tenors), curve_history.set_index("Date")