"""The three ML models: Random Forest, XGBoost, LightGBM.

Shared setup (so the comparison is fair):
- the same features (src/features.py), the same rows, the same time split (src/baselines.py)
- target = log(1 + sales): sales are very skewed, the log makes big and small series comparable;
  forecasts are transformed back with exp(x) - 1
- sample weight = Kaggle's series weight, so the models care most about what WMAE cares most about
- validation decides settings (boosting rounds via early stopping); the test period is forecast once,
  by models refitted on train + validation

Protocol:  fit(train) -> score(validation) -> refit(train + validation) -> score(test)
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from src.features import FEATURES

TRAIN_START = "2022-05-06"  # two years of history before validation (see docs/SOLUTION_DESIGN.md)
SEED = 42

PARAMS = {
    "random_forest": dict(n_estimators=100, max_samples=0.05, max_features=0.5, min_samples_leaf=20,
                          n_jobs=-1, random_state=SEED),
    "xgboost": dict(n_estimators=3000, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=20, tree_method="hist", early_stopping_rounds=100, random_state=SEED,
                    n_jobs=-1),
    "lightgbm": dict(n_estimators=3000, learning_rate=0.05, num_leaves=255, min_child_samples=50,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                     n_jobs=-1, verbose=-1, importance_type="gain"),
}


# Target / loss variants tested in experiment E3 (docs/EXPERIMENT_LOG.md)
TARGETS = {
    "log": {},                                       # log(1 + sales), squared error
    "raw_l1": {"objective": "l1"},                   # raw sales, absolute error = what WMAE measures
    "raw_tweedie": {"objective": "tweedie"},         # raw sales, loss built for skewed, non-negative data
}


def _xy(df: pd.DataFrame, target: str = "log", features: list[str] = FEATURES):
    y = df["sales"].clip(lower=0)
    return df[features], (np.log1p(y) if target == "log" else y), df["weight"]


def make_model(name: str, n_estimators: int | None = None, target: str = "log"):
    p = dict(PARAMS[name]) | TARGETS[target] if name == "lightgbm" else dict(PARAMS[name])
    if name == "xgboost" and target != "log":
        p["objective"] = {"raw_l1": "reg:absoluteerror", "raw_tweedie": "reg:tweedie"}[target]
    if n_estimators is not None:  # refit with the number of rounds found on validation
        p["n_estimators"] = n_estimators
        p.pop("early_stopping_rounds", None)
    return {"random_forest": RandomForestRegressor, "xgboost": xgb.XGBRegressor,
            "lightgbm": lgb.LGBMRegressor}[name](**p)


def fit(name: str, train: pd.DataFrame, valid: pd.DataFrame | None = None, n_estimators: int | None = None,
        target: str = "log", features: list[str] = FEATURES):
    X, y, w = _xy(train, target, features)
    model = make_model(name, n_estimators, target)
    model.target, model.features = target, list(features)
    t = time.time()
    if name == "random_forest" or valid is None:
        model.fit(X, y, sample_weight=w)
    elif name == "xgboost":
        Xv, yv, wv = _xy(valid, target, features)
        model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], sample_weight_eval_set=[wv], verbose=False)
    else:
        Xv, yv, wv = _xy(valid, target, features)
        model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_sample_weight=[wv],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    model.fit_seconds = round(time.time() - t)
    return model


def best_rounds(name: str, model) -> int | None:
    if name == "xgboost":
        return model.best_iteration + 1
    if name == "lightgbm":
        return model.best_iteration_
    return None


def predict(model, df: pd.DataFrame) -> np.ndarray:
    raw = model.predict(df[getattr(model, "features", FEATURES)])
    return np.clip(np.expm1(raw) if getattr(model, "target", "log") == "log" else raw, 0, None)
