# Solution design (course task T7)

## 1. Model candidates
| Model | Idea | Strengths for this case | Weaknesses | Decision |
|---|---|---|---|---|
| Seasonal naive | sales on the same weekday 2 weeks earlier | no training, a fair floor | ignores trend, promotions, holidays | **baseline** |
| Weekday mean 4w | average of the same weekday 2–5 weeks earlier | smooths one-off spikes | same as above | **baseline (the bar)** |
| ARIMA / exponential smoothing | one statistical model per series | well understood | 5,390 separate models, no promotions or prices | not used |
| Random Forest | average of many trees, each on a bootstrap sample | robust, few settings | slow on millions of rows, no extrapolation | **compared** |
| XGBoost | trees built one after another on the remaining errors, with regularisation | strong on tabular data | more settings to tune | **compared** |
| LightGBM | gradient boosting with histogram splits and leaf-wise growth | fastest on millions of rows, handles missing values | can overfit small groups | **compared** |

**Why tree models:** the data is tabular, with a mix of categories (warehouse, category levels), prices,
calendar flags and lagged sales; relationships are non-linear (e.g. a discount only matters above ~10%).
Tree ensembles handle that without scaling and with missing values left as missing. One **global** model is
trained across all 5,390 series, so small series learn from similar products.

## 2. System workflow
```mermaid
flowchart LR
    A[Raw Kaggle files<br/>sales, inventory,<br/>calendar, weights] --> B[src/data_prep.py<br/>clean + join]
    B --> C[(clean.parquet<br/>4.0 M rows)]
    C --> D[src/features.py<br/>features ≥ 14 days old<br/>+ known-in-advance]
    D --> E[(features.parquet)]
    E --> F[src/baselines.py<br/>seasonal naive,<br/>weekday mean]
    E --> G[src/models.py<br/>RF, XGBoost, LightGBM]
    F --> H[src/metrics.py<br/>WMAE, bias]
    G --> H
    H --> I[Validation: choose model]
    I --> J[Test: judge once]
    J --> K[Business impact<br/>stock-outs, overstock,<br/>fill rate]
```

## 3. Evaluation metrics
- **WMAE** (main, Kaggle's metric): Σ wᵢ·|actualᵢ − forecastᵢ| / Σ wᵢ with the per-series weights from
  `test_weights.csv`. Lower is better; it is in units sold (or kg), weighted by business importance.
- **Bias**: Σ(forecast − actual) / Σ actual. A forecast that is consistently low causes stock-outs.
- **Relative improvement** vs the best baseline: 1 − WMAE_model / WMAE_baseline.
- Reported overall and per warehouse, product category (L1) and demand segment.

## 4. Validation strategy
Time-based hold-out, never random: a random split would let the model learn from days after the ones it predicts.

| Window | Dates | Role |
|---|---|---|
| Train | 2022-05-06 to 2024-05-05 | fit (two years: recent behaviour, fits in memory) |
| Validation | 2024-05-06 to 2024-05-19 | early stopping, comparing models and experiments |
| Test | 2024-05-20 to 2024-06-02 | final evaluation, once, after refitting on train + validation |

The 14-day windows match the forecast horizon: every sales feature is at least 14 days old, so all features are known
on the forecast day for every day of the window.

## 5. Experiment plan
| # | Experiment | Question | Compared on |
|---|---|---|---|
| E1 | Baselines | what does "no model" achieve? | validation, test |
| E2 | RF vs XGBoost vs LightGBM, same features | which algorithm fits best? | validation |
| E3 | Target and loss (log + squared error vs raw + absolute error) | does the training goal match WMAE? fixes bias? | validation |
| E4 | Longer training history | does more history help or hurt? | validation |
| E5 | Feature groups removed one at a time | which information carries the forecast? | validation |
| E6 | Winner refitted on train + validation | final, honest score | test (once) |

Every experiment is logged in `docs/EXPERIMENT_LOG.md` with its settings and validation WMAE.

## 6. Final choice and justification
Selected by the rule fixed before the test (lowest validation WMAE per algorithm; see `docs/EXPERIMENT_LOG.md`):

**LightGBM, trained on raw sales with a Tweedie loss, three years of history (experiment E4).**

| Reason | Evidence |
|---|---|
| Lowest validation error of all setups | validation WMAE 20.86 vs 21.30 (best XGBoost) and 24.41 (Random Forest) |
| Almost unbiased | validation bias −1.5%, vs −6.9% to −12.9% for the log-target models |
| Fastest of the strong models | same data and loss: LightGBM 100 s (E3a) vs XGBoost 192 s (E3b) to train on 2 CPU cores |
| Handles missing values and categories natively | no imputation of "product not offered" days |

Confirmed on the test weeks: WMAE 19.43, 39% below the best baseline. XGBoost is a close second (20.02) and a sensible fallback.

**How the plan evolved (CRISP-DM is iterative):** the first validation run showed all models forecasting too low. Experiment E3
(raw sales + Tweedie loss) and E4 (longer history) were added to the plan because of that finding, before any test result was seen.
