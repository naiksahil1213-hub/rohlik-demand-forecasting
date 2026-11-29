# Experiment log (course task T9)

All numbers are produced by `python -m src.train` and saved in `results/experiments.csv` and `results/test_scores.csv`.
Validation = 2024-05-06 to 2024-05-19, test = 2024-05-20 to 2024-06-02.

## Validation experiments
| ID | Question | Model | Target / loss | Train start | Features | Val WMAE | Val bias | Rounds | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| E1 | baseline | seasonal_naive | - | - | 0 | 38.76 | -5.8% |  | 0 |
| E1 | baseline | weekday_mean_4w | - | - | 0 | 33.06 | -4.0% |  | 0 |
| E2a | algorithm comparison | random_forest | log | 2022-05-06 | 30 | 24.41 | -12.9% |  | 261 |
| E2b | algorithm comparison | xgboost | log | 2022-05-06 | 30 | 21.56 | -6.9% | 2479 | 466 |
| E2c | algorithm comparison | lightgbm | log | 2022-05-06 | 30 | 21.60 | -7.6% | 1251 | 145 |
| E3a | loss: raw sales + Tweedie | lightgbm | raw_tweedie | 2022-05-06 | 30 | 21.19 | -1.8% | 592 | 100 |
| E3b | loss: raw sales + Tweedie | xgboost | raw_tweedie | 2022-05-06 | 30 | 21.30 | -1.6% | 831 | 192 |
| E4 | longer history (3 years) | lightgbm | raw_tweedie | 2021-05-06 | 30 | 20.86 | -1.5% | 967 | 176 |
| E5a | without price and discount | lightgbm | raw_tweedie | 2022-05-06 | 27 | 29.31 | -2.8% | 163 | 39 |
| E5b | without total_orders | lightgbm | raw_tweedie | 2022-05-06 | 29 | 21.60 | -7.0% | 683 | 97 |

Also tried, not completed: **LightGBM with raw sales and absolute-error loss** (the loss that matches WMAE directly).
Stopped after 27 minutes without finishing on 2.4 million rows: not practical on this hardware.

## Selection rule (fixed before the test)
For each algorithm, the setup with the lowest validation WMAE is refitted on train + validation and forecasts the
test weeks once: LightGBM → E4, XGBoost → E3b, Random Forest → E2a.
Not tested for lack of time: XGBoost and Random Forest with three years of history.

## Test (once)
| Model | Test WMAE | Test bias |
|---|---|---|
| lightgbm | 19.43 | -2.1% |
| xgboost | 20.02 | -2.4% |
| random_forest | 22.13 | -9.7% |
| weekday_mean_4w | 31.93 | -0.7% |
| seasonal_naive | 37.45 | +1.6% |

## What we learned
1. **Training goal matters as much as the algorithm.** Log-sales with squared error made every model forecast low;
   raw sales with a Tweedie loss removed most of the bias and lowered WMAE (E2 → E3).
2. **More history helps** LightGBM (E3a 21.19 → E4 20.86).
3. **Price and discount carry essential information** (E5a: +38% error without them); `total_orders` adds little (E5b: +2%).
4. **Random Forest is the weakest** here: it cannot use a Tweedie loss and averages log-scale trees, so it keeps a ~10% low bias.
