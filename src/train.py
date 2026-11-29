"""Run all experiments on the validation weeks, then the final test, and save every result.

    python -m src.train            # everything (about 45 minutes on a laptop-class machine)

Outputs (in results/):
- experiments.csv        one row per experiment: settings, validation WMAE and bias, rounds, training time
- validation_forecasts.parquet, test_forecasts.parquet   forecasts of every model, for analysis and business impact
- test_scores.csv        final test WMAE and bias per model
"""
import json
from pathlib import Path

import pandas as pd

from src.baselines import TEST, TRAIN_END, VALIDATION, baseline_forecasts, window
from src.features import FEATURES
from src.metrics import score
from src.models import TRAIN_START, best_rounds, fit, predict

RESULTS = Path("results")
KEEP = ["date", "unique_id", "warehouse", "L1", "sales", "weight"]

PRICE = ["sell_price_main", "max_discount", "price_ratio"]
EXPERIMENTS = [  # id, question, model, target, training start, features
    ("E2a", "algorithm comparison", "random_forest", "log", TRAIN_START, FEATURES),
    ("E2b", "algorithm comparison", "xgboost", "log", TRAIN_START, FEATURES),
    ("E2c", "algorithm comparison", "lightgbm", "log", TRAIN_START, FEATURES),
    ("E3a", "loss: raw sales + Tweedie", "lightgbm", "raw_tweedie", TRAIN_START, FEATURES),
    ("E3b", "loss: raw sales + Tweedie", "xgboost", "raw_tweedie", TRAIN_START, FEATURES),
    ("E4", "longer history (3 years)", "lightgbm", "raw_tweedie", "2021-05-06", FEATURES),
    ("E5a", "without price and discount", "lightgbm", "raw_tweedie", TRAIN_START, [f for f in FEATURES if f not in PRICE]),
    ("E5b", "without total_orders", "lightgbm", "raw_tweedie", TRAIN_START, [f for f in FEATURES if f != "total_orders"]),
]


def run():
    RESULTS.mkdir(exist_ok=True)
    f = pd.read_parquet("data/processed/features.parquet")
    val, test = window(f, *VALIDATION), window(f, *TEST)

    # E1: baselines
    rows, val_fc = [], [baseline_forecasts(f, *VALIDATION)]
    for name, g in val_fc[0].groupby("model"):
        s = score(g).iloc[0]
        rows.append(dict(id="E1", question="baseline", model=name, target="-", train_start="-",
                         n_features=0, val_wmae=s.wmae, val_bias=s.bias, rounds=None, fit_seconds=0))

    # E2-E5: models on the validation weeks
    fitted = {}
    for eid, question, name, target, start, feats in EXPERIMENTS:
        m = fit(name, window(f, start, TRAIN_END), val, target=target, features=feats)
        p = predict(m, val)
        s = score(val.assign(forecast=p)).iloc[0]
        rows.append(dict(id=eid, question=question, model=name, target=target, train_start=start,
                         n_features=len(feats), val_wmae=s.wmae, val_bias=s.bias,
                         rounds=best_rounds(name, m), fit_seconds=m.fit_seconds))
        fitted[eid] = (name, target, start, feats, best_rounds(name, m))
        val_fc.append(val[KEEP].assign(model=f"{name}:{eid}", forecast=p))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "experiments.csv", index=False)
    pd.concat(val_fc).to_parquet(RESULTS / "validation_forecasts.parquet", index=False)

    # E6: final test, once. Rule fixed in advance: for each algorithm, the experiment with the
    # lowest validation WMAE is refitted on train + validation and forecasts the test weeks.
    exp = pd.DataFrame(rows)
    FINAL = (exp[exp.id != "E1"].sort_values("val_wmae").groupby("model").head(1)
             .set_index("model")["id"].to_dict())
    print("final setups:", FINAL, flush=True)
    test_fc, importance = [baseline_forecasts(f, *TEST)], []
    for name, eid in FINAL.items():
        _, target, start, feats, rounds = fitted[eid]
        m = fit(name, window(f, start, VALIDATION[1]), n_estimators=rounds, target=target, features=feats)
        test_fc.append(test[KEEP].assign(model=name, forecast=predict(m, test)))
        imp = pd.Series(m.feature_importances_, index=feats, dtype=float)
        importance.append((imp / imp.sum()).rename(name))
        if name == "lightgbm":
            m.booster_.save_model(str(RESULTS / "lightgbm_final.txt"))
        print("test forecast done:", name, flush=True)
    pd.concat(importance, axis=1).to_csv(RESULTS / "feature_importance.csv")
    test_fc = pd.concat(test_fc)
    test_fc.to_parquet(RESULTS / "test_forecasts.parquet", index=False)
    scores = score(test_fc, by="model").sort_values("wmae")
    scores.to_csv(RESULTS / "test_scores.csv", index=False)
    print(scores.to_string(index=False))
    json.dump({"validation": VALIDATION, "test": TEST, "train_end": TRAIN_END, "final": FINAL},
              open(RESULTS / "run_info.json", "w"), indent=1)


if __name__ == "__main__":
    run()
