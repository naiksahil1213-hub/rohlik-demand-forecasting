"""Splits and baseline forecasts.

Every forecast for day d is made 14 days ahead at most, so it may only use sales from d-14 or earlier.
- seasonal_naive:  sales on the same weekday two weeks earlier (d-14), the course team's baseline
- weekday_mean_4w: average of the same weekday 2, 3, 4 and 5 weeks earlier (d-14 ... d-35)
If a series has no sales on those days (not offered), the forecast falls back to the 56-day mean, then 0.
"""
import pandas as pd

TRAIN_END = "2024-05-05"
VALIDATION = ("2024-05-06", "2024-05-19")
TEST = ("2024-05-20", "2024-06-02")


def window(f: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return f[(f["date"] >= start) & (f["date"] <= end)]


def baseline_forecasts(f: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    w = window(f, start, end)
    keep = ["date", "unique_id", "warehouse", "L1", "sales", "weight"]
    fallback = w["mean_56d"].fillna(0)
    seasonal = w["lag_14"].fillna(w["lag_21"]).fillna(w["weekday_mean_4w"]).fillna(fallback)
    weekday = w["weekday_mean_4w"].fillna(fallback)
    return pd.concat([w[keep].assign(model="seasonal_naive", forecast=seasonal.values),
                      w[keep].assign(model="weekday_mean_4w", forecast=weekday.values)], ignore_index=True)
