"""Stock simulation checked on a hand-made example. Run: python -m pytest -q"""
import pandas as pd

from src.business_impact import kpis, simulate


def test_simulation_by_hand():
    # one series, two days, forecast 10, sigma 0 -> stock 10 both days
    fc = pd.DataFrame({"model": "m", "unique_id": 1, "warehouse": "W", "L1": "X",
                       "date": pd.to_datetime(["2024-05-20", "2024-05-21"]),
                       "sales": [12.0, 7.0], "forecast": [10.0, 10.0], "weight": 1.0})
    sigma = pd.DataFrame({"model": ["m"], "unique_id": [1], "sigma": [0.0]})
    k = kpis(simulate(fc, sigma, 0.95)).iloc[0]
    assert k.stockout_rate == 0.5            # day 1: demand 12 > stock 10
    assert k.fill_rate == (10 + 7) / 19      # served 10 + 7 of 19
    assert k.overstock_units == 3            # day 2: 10 - 7 left over
