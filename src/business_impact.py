"""Business impact (course task T10): what does a better forecast change in the warehouse?

Policy (one stock decision per product, warehouse and day, as for perishable groceries):
    stock = forecast + safety stock,   safety stock = z * sigma
- sigma = spread of the model's own forecast errors for that series on the VALIDATION weeks
  (root mean squared error, so it includes the model's bias); never measured on the test weeks
- z from the target service level: 90% -> 1.28, 95% -> 1.64, 99% -> 2.33
- unmet demand is lost; stock left at the end of the day counts as overstock (perishable)

KPIs on the test weeks (all in units, Rohlik's costs are not public):
- stock-out rate = share of product-days where demand > stock
- fill rate      = sum(min(stock, demand)) / sum(demand)
- overstock      = sum(max(stock - demand, 0)), also as % of demand
Limitation: recorded sales are not true demand on days a product ran out (availability < 1).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

SERVICE_LEVELS = [0.90, 0.95, 0.99]


def error_spread(val_fc: pd.DataFrame) -> pd.DataFrame:
    """Per model and series: RMSE of the validation errors (sigma). Series without validation data get the
    median sigma of their warehouse and category."""
    e = val_fc.assign(sq=(val_fc["sales"] - val_fc["forecast"]) ** 2)
    sig = e.groupby(["model", "unique_id"]).sq.mean().pow(0.5).rename("sigma").reset_index()
    return sig


def simulate(test_fc: pd.DataFrame, sigma: pd.DataFrame, service_level: float) -> pd.DataFrame:
    z = norm.ppf(service_level)
    d = test_fc.merge(sigma, on=["model", "unique_id"], how="left")
    group_median = d.groupby(["model", "warehouse", "L1"]).sigma.transform("median")
    d["sigma"] = d["sigma"].fillna(group_median).fillna(0)
    d["stock"] = np.clip(d["forecast"] + z * d["sigma"], 0, None)
    d["served"] = np.minimum(d["stock"], d["sales"])
    d["leftover"] = np.clip(d["stock"] - d["sales"], 0, None)
    d["stockout"] = d["sales"] > d["stock"]
    return d.assign(service_level=service_level)


def kpis(sim: pd.DataFrame) -> pd.DataFrame:
    g = sim.groupby(["service_level", "model"])
    out = pd.DataFrame({
        "stockout_rate": g.stockout.mean(),
        "fill_rate": g.served.sum() / g.sales.sum(),
        "overstock_units": g.leftover.sum(),
        "overstock_pct_of_demand": g.leftover.sum() / g.sales.sum(),
        "stock_units": g.stock.sum(),
    })
    return out.reset_index()
