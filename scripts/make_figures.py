"""Create the figures used in the README and the presentation from the saved results.

Run from the repo root after `python -m src.train`:  python scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.business_impact import SERVICE_LEVELS, error_spread, kpis, simulate  # noqa: E402
from src.metrics import score  # noqa: E402

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)
NAVY, GREY, AMBER = "#1f3a5f", "#b8b8b8", "#d99a1e"
NAMES = {"seasonal_naive": "Seasonal naive", "weekday_mean_4w": "Weekday mean 4w",
         "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

test = pd.read_parquet("results/test_forecasts.parquet")
val = pd.read_parquet("results/validation_forecasts.parquet")
exp = pd.read_csv("results/experiments.csv")

# 1. Test WMAE by model
ts = score(test, by="model").set_index("model").wmae.sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 3.6))
colors = [GREY if m in ("seasonal_naive", "weekday_mean_4w") else NAVY for m in ts.index]
colors[-1] = AMBER
bars = ax.barh([NAMES[m] for m in ts.index], ts.values, color=colors)
ax.bar_label(bars, fmt="%.2f", padding=4)
ax.set_xlabel("Test WMAE (lower is better)")
ax.set_title("LightGBM cuts the weighted error by 39% against the best baseline", loc="left")
fig.tight_layout(); fig.savefig(OUT / "test_wmae_by_model.png", dpi=160); plt.close(fig)

# 2. Business impact: overstock and stock-out rate by service level
best = "lightgbm"
final_id = exp[exp.model == best].sort_values("val_wmae").id.iloc[0]
v = val[val.model.isin(["weekday_mean_4w", f"{best}:{final_id}"])].replace({"model": {f"{best}:{final_id}": best}})
t = test[test.model.isin(["weekday_mean_4w", best])]
res = kpis(pd.concat([simulate(t, error_spread(v), s) for s in SERVICE_LEVELS]))
res.to_csv("results/business_impact.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for m, c in [("weekday_mean_4w", GREY), (best, NAVY)]:
    r = res[res.model == m]
    axes[0].plot(r.service_level * 100, r.overstock_pct_of_demand * 100, marker="o", color=c, label=NAMES[m])
    axes[1].plot(r.service_level * 100, r.stockout_rate * 100, marker="o", color=c, label=NAMES[m])
axes[0].set_title("Overstock (% of demand)", loc="left"); axes[1].set_title("Stock-out rate (% of product-days)", loc="left")
for a in axes:
    a.set_xticks([90, 95, 99]); a.set_xlabel("Target service level (%)"); a.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "business_impact.png", dpi=160); plt.close(fig)

# 3. WMAE by warehouse, best model vs best baseline
pair = test[test.model.isin([best, "weekday_mean_4w"])]
wh = score(pair, by=["warehouse", "model"]).pivot(index="warehouse", columns="model", values="wmae")
wh = wh.sort_values(best)
fig, ax = plt.subplots(figsize=(8, 3.8))
y = range(len(wh))
ax.barh([i + 0.2 for i in y], wh["weekday_mean_4w"], height=0.4, color=GREY, label="Weekday mean 4w")
ax.barh([i - 0.2 for i in y], wh[best], height=0.4, color=NAVY, label="LightGBM")
ax.set_yticks(list(y)); ax.set_yticklabels(wh.index); ax.set_xlabel("Test WMAE")
ax.set_title("Every warehouse improves; Frankfurt least (shortest history)", loc="left"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "wmae_by_warehouse.png", dpi=160); plt.close(fig)

# 4. Validation experiments
e = exp.assign(label=exp.id + "  " + exp.model.map(NAMES) + " · " + exp.target.replace({"-": "baseline"}))
e = e.sort_values("val_wmae", ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(e.label, e.val_wmae, color=[GREY if i == "E1" else NAVY for i in e.id])
ax.axvline(exp.loc[exp.id == "E1", "val_wmae"].min(), color=AMBER, ls="--", lw=1.2)
ax.set_xlabel("Validation WMAE"); ax.set_title("Experiment log: every model beats the best baseline (dashed)", loc="left")
fig.tight_layout(); fig.savefig(OUT / "experiments.png", dpi=160); plt.close(fig)
print("saved:", sorted(p.name for p in OUT.glob("*.png")))
