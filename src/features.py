"""Features for the 14-day forecast.

Rule: every feature built from past sales or prices is at least MIN_AGE = 14 days old for the target day,
so one model can forecast any of the next 14 days with information known on the forecast day.
Features known in advance (calendar, holidays, planned prices and discounts, Kaggle's total_orders)
use the target day itself.

Missing days (the product was not offered) stay missing (NaN): unknown, not zero sales.
"""
import numpy as np
import pandas as pd

MIN_AGE = 14  # forecast horizon

CATEGORICAL = ["warehouse", "L1", "L2", "L3", "L4"]  # text columns, used as integer codes
FEATURES = ["unique_id"] + [f"{c}_code" for c in CATEGORICAL] + [
    # past sales, all >= 14 days old
    "lag_14", "lag_21", "lag_28", "lag_35", "lag_364", "weekday_mean_4w",
    "mean_14d", "mean_56d", "std_56d", "offered_share_56d",
    # price, discount, orders: known for the target day
    "sell_price_main", "max_discount", "price_ratio", "total_orders",
    # calendar: known for the target day
    "day_of_week", "day_of_month", "month", "week_of_year",
    "holiday", "shops_closed", "school_holidays", "winter_school_holidays",
    "days_to_closure", "days_since_closure",
]


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """One row per date (full daily calendar), one column per series."""
    w = df.pivot(index="date", columns="unique_id", values=col).astype("float32")
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))


def _closure_distances(calendar_rows: pd.DataFrame) -> pd.DataFrame:
    """Days until the next / since the last shops-closed day, per warehouse and date (capped at 30)."""
    out = []
    for wh, g in calendar_rows.groupby("warehouse"):
        g = g.sort_values("date").set_index("date")
        closed = g.index[g["shops_closed"] == 1]
        dates = g.index.values
        nxt = np.searchsorted(closed.values, dates, side="left")
        prv = np.searchsorted(closed.values, dates, side="right") - 1
        to_next = np.where(nxt < len(closed), (closed.values[np.minimum(nxt, len(closed) - 1)] - dates)
                           / np.timedelta64(1, "D"), 30)
        since = np.where(prv >= 0, (dates - closed.values[np.maximum(prv, 0)]) / np.timedelta64(1, "D"), 30)
        out.append(pd.DataFrame({"warehouse": wh, "date": g.index,
                                 "days_to_closure": np.minimum(to_next, 30),
                                 "days_since_closure": np.minimum(since, 30)}))
    return pd.concat(out, ignore_index=True)


def build_features(df: pd.DataFrame, calendar: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the clean table with all feature columns added (float32 where possible)."""
    sales = _wide(df, "sales")
    price = _wide(df, "sell_price_main")
    lag = lambda w, k: w.shift(k)
    old = lag(sales, MIN_AGE)  # the most recent sales known on the forecast day

    feats = {
        "lag_14": lag(sales, 14), "lag_21": lag(sales, 21), "lag_28": lag(sales, 28),
        "lag_35": lag(sales, 35), "lag_364": lag(sales, 364),
        "weekday_mean_4w": pd.concat([lag(sales, k) for k in (14, 21, 28, 35)]).groupby(level=0).mean(),
        "mean_14d": old.rolling(14, min_periods=4).mean(),
        "mean_56d": old.rolling(56, min_periods=14).mean(),
        "std_56d": old.rolling(56, min_periods=14).std(),
        "offered_share_56d": old.notna().astype("float32").rolling(56, min_periods=1).mean(),
        "price_median_56d": lag(price, MIN_AGE).rolling(56, min_periods=7).median(),
    }
    long = pd.concat({k: v.stack() for k, v in feats.items()}, axis=1)
    long.index.names = ["date", "unique_id"]
    out = df.merge(long.reset_index(), on=["date", "unique_id"], how="left")

    out["price_ratio"] = (out["sell_price_main"] / out.pop("price_median_56d")).astype("float32")
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype("int16")

    cal = calendar if calendar is not None else out[["warehouse", "date", "shops_closed"]].drop_duplicates()
    out = out.merge(_closure_distances(cal), on=["warehouse", "date"], how="left")

    for c in CATEGORICAL:  # integer codes work for all three tree models; the text column is kept for analysis
        out[f"{c}_code"] = out[c].astype("category").cat.codes.astype("int16")
    num = out.select_dtypes("float64").columns
    out[num] = out[num].astype("float32")
    return out


if __name__ == "__main__":
    clean = pd.read_parquet("data/processed/clean.parquet")
    calendar = pd.read_csv("data/raw/calendar.csv", parse_dates=["date"])
    f = build_features(clean, calendar)
    f.to_parquet("data/processed/features.parquet", index=False)
    print(f"{len(f):,} rows, {len(FEATURES)} features")
