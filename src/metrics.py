"""Forecast accuracy metrics.

WMAE (Kaggle's metric) = sum(w * |actual - forecast|) / sum(w), w = series weight from test_weights.csv
Bias               = sum(forecast - actual) / sum(actual)   (+ means the forecast is too high)
"""
import numpy as np
import pandas as pd


def wmae(actual, forecast, weight) -> float:
    a, f, w = (np.asarray(x, float) for x in (actual, forecast, weight))
    return float((w * np.abs(a - f)).sum() / w.sum())


def bias(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float((f - a).sum() / a.sum())


def score(df: pd.DataFrame, by=None, forecast="forecast") -> pd.DataFrame:
    """WMAE and bias overall (by=None) or per group, e.g. by=["model", "warehouse"]."""
    def one(g):
        return pd.Series({"wmae": wmae(g["sales"], g[forecast], g["weight"]),
                          "bias": bias(g["sales"], g[forecast]), "rows": len(g)})
    if by is None:
        return one(df).to_frame().T
    return df.groupby(by, observed=True)[["sales", forecast, "weight"]].apply(one).reset_index()
