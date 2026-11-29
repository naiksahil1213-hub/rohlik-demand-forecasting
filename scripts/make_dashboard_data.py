"""Build the summary tables behind the interactive dashboard (dashboard/data/*.csv).

Run from the project root after `python -m src.train`:
    python scripts/make_dashboard_data.py

Every table is aggregated from data/processed/clean.parquet and the saved results in results/.
"All" rows are computed separately (not summed), so ratios stay correct.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.business_impact import error_spread, simulate  # noqa: E402

OUT = Path("dashboard/data")
OUT.mkdir(parents=True, exist_ok=True)
LABELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "random_forest": "Random Forest",
          "weekday_mean_4w": "Weekday mean 4w", "seasonal_naive": "Seasonal naive"}
SERVICE_LEVELS = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]


def with_all(df, col="warehouse"):
    """Yield ("All", whole table) and then one group per value of col."""
    yield "All", df
    yield from df.groupby(col)


def wmae(g):
    return (g.weight * (g.sales - g.forecast).abs()).sum() / g.weight.sum()


# ---------- history: demand patterns ----------
df = pd.read_parquet("data/processed/clean.parquet",
                     columns=["unique_id", "date", "warehouse", "sales", "max_discount", "L1", "product_unique_id"])

pd.DataFrame([{"rows": len(df), "series": df.unique_id.nunique(), "products": df.product_unique_id.nunique(),
               "warehouses": df.warehouse.nunique(), "first_day": str(df.date.min().date()),
               "last_day": str(df.date.max().date())}]).to_csv(OUT / "overview.csv", index=False)

# units per full week
df["week"] = df.date.dt.to_period("W-SUN").dt.start_time
w = df.groupby(["week", "warehouse"]).agg(units=("sales", "sum"), days=("date", "nunique")).reset_index()
w = w[w.days == 7]
total = w.groupby("week").units.sum().reset_index().assign(warehouse="All")
weekly = pd.concat([total, w[["week", "warehouse", "units"]]])
weekly["units"] = weekly.units.round(0).astype(int)
weekly["week"] = weekly.week.dt.strftime("%Y-%m-%d")
weekly.to_csv(OUT / "weekly_units.csv", index=False)

# weekday index: sales relative to each series' median, average weekday = 100
df["rel"] = df.sales / df.groupby("unique_id").sales.transform("median").replace(0, np.nan)
df["dow"] = df.date.dt.dayofweek
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
rows = []
for wh, g in with_all(df):
    m = g.groupby("dow").rel.mean()
    for d, v in (m / m.mean() * 100).round(0).items():
        rows.append((wh, d, names[d], int(v)))
pd.DataFrame(rows, columns=["warehouse", "dow", "weekday", "index"]).to_csv(OUT / "weekday_index.csv", index=False)

# discount lift: median relative sales in a discount band / median without discount
df["band"] = pd.cut(df.max_discount, [-1, 0, 0.1, 0.2, 0.3, 0.5, 1.01],
                    labels=["none", "0–10%", "10–20%", "20–30%", "30–50%", ">50%"])
rows = []
for cat, g in with_all(df, "L1"):
    base = g[g.band == "none"].rel.median()
    for band, gb in g.groupby("band", observed=True):
        if band != "none":
            rows.append((cat, str(band), round(gb.rel.median() / base, 2), len(gb)))
pd.DataFrame(rows, columns=["category", "discount", "lift", "rows"]).to_csv(OUT / "discount_lift.csv", index=False)

# ---------- results: models ----------
test = pd.read_parquet("results/test_forecasts.parquet")
val = pd.read_parquet("results/validation_forecasts.parquet")
exp = pd.read_csv("results/experiments.csv")

rows = []
for wh, g in with_all(test):
    base = wmae(g[g.model == "weekday_mean_4w"])
    for m in LABELS:
        gm = g[g.model == m]
        s = wmae(gm)
        rows.append((wh, LABELS[m], round(s, 2), round((gm.forecast.sum() / gm.sales.sum() - 1) * 100, 1),
                     round((1 - s / base) * 100, 1)))
pd.DataFrame(rows, columns=["warehouse", "model", "wmae", "bias_pct", "vs_baseline_pct"]).to_csv(OUT / "model_scores.csv", index=False)

d = test[test.model.isin(["lightgbm", "weekday_mean_4w"])]
daily = []
for wh, g in with_all(d):
    p = g.pivot_table(index="date", columns="model", values="forecast", aggfunc="sum")
    a = g[g.model == "lightgbm"].groupby("date").sales.sum()
    t = pd.DataFrame({"actual": a, "lightgbm": p["lightgbm"], "baseline": p["weekday_mean_4w"]}).round(0).astype(int)
    daily.append(t.reset_index().assign(warehouse=wh))
daily = pd.concat(daily)
daily["date"] = pd.to_datetime(daily.date).dt.strftime("%Y-%m-%d")
daily[["date", "warehouse", "actual", "lightgbm", "baseline"]].to_csv(OUT / "test_daily.csv", index=False)

d = d.assign(dow=pd.to_datetime(d.date).dt.day_name())
rows = []
for wh, g in with_all(d):
    for dim, col in [("Category", "L1"), ("Weekday", "dow")]:
        for v, gg in g.groupby(col):
            lw, bw = wmae(gg[gg.model == "lightgbm"]), wmae(gg[gg.model == "weekday_mean_4w"])
            rows.append((wh, dim, v, round(lw, 2), round(bw, 2), round((1 - lw / bw) * 100, 1)))
pd.DataFrame(rows, columns=["warehouse", "dimension", "group", "lightgbm_wmae", "baseline_wmae",
                            "improvement_pct"]).to_csv(OUT / "error_by_group.csv", index=False)

e = exp.assign(model=exp.model.map(LABELS), val_wmae=exp.val_wmae.round(2), val_bias_pct=(exp.val_bias * 100).round(1))
e["label"] = e.id + " · " + e.model
e[["id", "label", "question", "model", "target", "val_wmae", "val_bias_pct"]].to_csv(OUT / "experiments.csv", index=False)

# ---------- results: stock simulation ----------
final_id = exp[exp.model == "lightgbm"].sort_values("val_wmae").id.iloc[0]
v = val[val.model.isin(["weekday_mean_4w", f"lightgbm:{final_id}"])].replace({"model": {f"lightgbm:{final_id}": "lightgbm"}})
t = test[test.model.isin(["weekday_mean_4w", "lightgbm"])]
sigma = error_spread(v)
rows, cat = [], []
for s in SERVICE_LEVELS:
    sim = simulate(t, sigma, s)
    for wh, g in with_all(sim):
        r = {"warehouse": wh, "service_level": f"{s * 100:g}%", "target": s * 100}
        for m, k in [("weekday_mean_4w", "base"), ("lightgbm", "lgbm")]:
            gm = g[g.model == m]
            r[f"stockout_{k}"] = round(gm.stockout.mean() * 100, 1)
            r[f"fill_{k}"] = round(gm.served.sum() / gm.sales.sum() * 100, 1)
            r[f"overstock_{k}"] = round(gm.leftover.sum() / gm.sales.sum() * 100, 1)
            r[f"_stock_{k}"] = gm.stock.sum()
        r["overstock_reduction_pct"] = round((1 - r["overstock_lgbm"] / r["overstock_base"]) * 100, 1)
        r["stock_reduction_pct"] = round((1 - r.pop("_stock_lgbm") / r.pop("_stock_base")) * 100, 1)
        rows.append(r)
        if s == 0.95:
            for c, gc in g.groupby("L1"):
                b, lg = gc[gc.model == "weekday_mean_4w"], gc[gc.model == "lightgbm"]
                ob, ol = b.leftover.sum() / b.sales.sum(), lg.leftover.sum() / lg.sales.sum()
                cat.append((wh, c, round(ob * 100, 1), round(ol * 100, 1),
                            round((1 - lg.leftover.sum() / b.leftover.sum()) * 100, 1)))
pd.DataFrame(rows).to_csv(OUT / "stock_impact.csv", index=False)
pd.DataFrame(cat, columns=["warehouse", "category", "overstock_base_pct", "overstock_lgbm_pct",
                           "overstock_reduction_pct"]).to_csv(OUT / "impact_by_category.csv", index=False)

print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.csv"))))
