# Project charter: Rohlik demand forecasting

*Written before any modelling. The targets below are hypotheses to test, not claims.*

Context: semester project in the course Industrial Analytics (IBS6, Furtwangen University, WS 2026/27),
built end to end by Sahil Naik. Course tasks T1–T6 (project definition, business case, data understanding,
milestone) were done as a team of three; this repository re-implements the pipeline on its own and covers
T7–T12. Shared team decisions are credited where they are used.

## 1. Business problem
Rohlik is an online grocer that delivers from its own warehouses. Every day planners decide how much of each
product to stock in each warehouse, and much of it is perishable. A forecast that is too low causes stock-outs
and lost orders; one that is too high causes waste and cash tied up in stock.

## 2. Business question
> How accurately can we forecast daily sales for every product in every warehouse for the next 14 days,
> and how much does a better forecast reduce stock-outs and overstock?

## 3. Objectives
| # | Objective | Measured by | Course task |
|---|---|---|---|
| O1 | Clean, reproducible data pipeline | one table built from the raw files by code | T4 |
| O2 | Fair benchmark | WMAE and bias of seasonal-naive and weekday-mean forecasts | T8 |
| O3 | Better forecast | WMAE of Random Forest, XGBoost and LightGBM on the same split | T7–T9 |
| O4 | Understand the errors | WMAE by category, warehouse and demand segment | T9 |
| O5 | Business value | simulated stock-outs, overstock and fill rate, baseline vs best model | T10 |
| O6 | Communicate | README, dashboard, final presentation | T11–T12 |

## 4. Hypotheses
- **H1:** the best ML model has clearly lower test WMAE than seasonal naive.
- **H2:** the best ML model also beats the 4-week weekday mean, the toughest simple baseline.
- **H3:** with stock set from the best model's forecast, simulated stock-outs **and** overstock are lower than with the baseline.

If a hypothesis is false, the README says so.

## 5. Scope and split
- All 5,390 product-warehouse series, 7 warehouses, daily data from 2020-08-01 to 2024-06-02.
- Forecast horizon: **14 days**, so every sales-based feature is at least 14 days old.
- Time split (14 days each, all with real sales):

| Window | Dates | Used for |
|---|---|---|
| Train | until 2024-05-05 | fitting models |
| Validation | 2024-05-06 to 2024-05-19 | choosing models and settings |
| Test | 2024-05-20 to 2024-06-02 | judging, once |

Kaggle's own test period (3–16 June 2024) cannot be used: its real sales are not public.

## 6. Metrics
- **WMAE** (main) = Σ wᵢ·|actualᵢ − forecastᵢ| / Σ wᵢ, with Kaggle's per-series weights `test_weights.csv`.
  The weights reflect how much each product matters to Rohlik; small, expensive products can weigh a lot.
- **Bias** = Σ(forecast − actual) / Σ actual: does the forecast lean too high or too low?
- **Business KPIs (T10):** stock-out rate, overstock, fill rate.

## 7. Known data facts that shape the design
- 19.2% of days inside each series' history have no row (product not offered). Missing = unknown, never zero.
- 52 rows without sales (dropped) and 32 negative discounts (set to 0).
- `availability` exists only in the training file, so it is not a feature; `total_orders`, prices and discounts
  are given for the forecast days by Kaggle and are used as known-in-advance features (limitation: in practice
  total orders would itself be a forecast).

## 8. Risks
| Risk | Mitigation |
|---|---|
| Data leakage | time split, features at least 14 days old, settings chosen on validation only |
| 4 million rows on a laptop | float32, Random Forest trained on samples per tree |
| Short history in Munich and Frankfurt | missing values allowed, error checked per warehouse |
| No cost data | business impact in units and rates, not euros |
