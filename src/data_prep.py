"""Data preparation: raw Kaggle files -> one clean daily table.

One row per product-warehouse series (unique_id) and date, with sales, prices, discounts,
product categories, the warehouse's calendar and Kaggle's series weight.

Run from the repo root:  python -m src.data_prep
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
DISCOUNT_COLS = [f"type_{i}_discount" for i in range(7)]


def load_raw(raw_dir: Path = RAW_DIR) -> dict:
    """Read the four raw files used in this project (32-bit floats to save memory)."""
    float_cols = ["total_orders", "sales", "sell_price_main", "availability"] + DISCOUNT_COLS
    return {
        "sales": pd.read_csv(raw_dir / "sales_train.csv", parse_dates=["date"],
                             dtype={c: "float32" for c in float_cols}),
        "inventory": pd.read_csv(raw_dir / "inventory.csv"),
        "calendar": pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"]),
        "weights": pd.read_csv(raw_dir / "test_weights.csv"),
    }


def clean_sales(sales: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fix the data-quality problems found in exploration. Returns the clean table and a log of what changed."""
    log = {"rows_raw": len(sales)}

    missing = sales["sales"].isna()
    log["rows_without_sales_dropped"] = int(missing.sum())  # Munich / Frankfurt start-up days
    sales = sales[~missing].copy()

    negative = (sales[DISCOUNT_COLS] < 0)
    log["negative_discounts_set_to_0"] = int(negative.to_numpy().sum())
    sales[DISCOUNT_COLS] = sales[DISCOUNT_COLS].clip(lower=0)

    # one number per row: the biggest discount of any type that day
    sales["max_discount"] = sales[DISCOUNT_COLS].max(axis=1).astype("float32")
    log["rows_clean"] = len(sales)
    return sales, log


def integrate(sales: pd.DataFrame, inventory: pd.DataFrame, calendar: pd.DataFrame,
              weights: pd.DataFrame) -> pd.DataFrame:
    """Join product info, the warehouse calendar and Kaggle's weights. Row count must not change."""
    n = len(sales)
    inv = inventory.drop(columns="warehouse").rename(columns=lambda c: c.replace("_category_name_en", ""))
    cal = calendar.assign(holiday_name=calendar["holiday_name"].fillna("None"))

    df = (sales.merge(inv, on="unique_id", how="left")
               .merge(cal, on=["date", "warehouse"], how="left")
               .merge(weights, on="unique_id", how="left"))
    assert len(df) == n, "a join added or lost rows"
    return df


def build_clean_table(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict]:
    raw = load_raw(raw_dir)
    sales, log = clean_sales(raw["sales"])
    df = integrate(sales, raw["inventory"], raw["calendar"], raw["weights"])
    df = df.drop(columns=DISCOUNT_COLS).sort_values(["unique_id", "date"]).reset_index(drop=True)
    log["series"] = int(df["unique_id"].nunique())
    log["missing_values_after_join"] = int(df.drop(columns=["availability"]).isna().sum().sum())
    return df, log


if __name__ == "__main__":
    df, log = build_clean_table()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / "clean.parquet", index=False)
    for k, v in log.items():
        print(f"{k:32s} {v:,}")
    print(f"{'date range':32s} {df.date.min().date()} to {df.date.max().date()}")
