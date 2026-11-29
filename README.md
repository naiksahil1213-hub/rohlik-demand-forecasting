# Rohlik demand forecasting

**Forecasting 14 days of daily sales for 5,390 products in 7 warehouses of an online grocer, and measuring what a better forecast saves.**

Python · pandas · LightGBM · XGBoost · scikit-learn (Random Forest) · time-series validation · inventory simulation

![Test WMAE by model](docs/figures/test_wmae_by_model.png)

| | Result (test weeks 20 May – 2 June 2024, forecast once) |
|---|---|
| **Forecast error** | LightGBM WMAE **19.43**, **39% lower** than the best baseline (31.93) and **48% lower** than seasonal naive (37.45) |
| **Overstock** | **−34%** at the same 95% service target (68.0% → 45.0% of demand) |
| **Stock needed** | **−13%** in total, with fewer stock-out days (7.1% → 6.7%) and a higher fill rate (95.4% → 97.6%) |

**Start with [`notebooks/00_full_analysis.ipynb`](notebooks/00_full_analysis.ipynb)**: the complete analysis from business understanding to business impact, following CRISP-DM (feature description table with scales, six data-quality dimensions, raw vs processed data, all experiments, error analysis, stock simulation).

## The business problem
[Rohlik](https://www.rohlik.cz) is a Czech online grocer that delivers from its own warehouses. Every day, planners decide
how much of each product to stock in each warehouse, and much of it is perishable. A forecast that is too low means
stock-outs and lost orders; one that is too high means waste and cash tied up in stock.

**Question:** how accurately can we forecast daily sales for every product in every warehouse 14 days ahead, and how
much does a better forecast reduce stock-outs and overstock?

## Data
Kaggle [Rohlik Sales Forecasting Challenge v2](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2):
4,007,419 daily rows (2020-08-01 to 2024-06-02), 5,390 product-warehouse series, 7 warehouses in Czechia, Germany and Hungary,
with prices, discounts, order totals and a holiday calendar. Download instructions: [`data/README.md`](data/README.md).

Kaggle's own test labels are not public (its `solution.csv` contains only zeros), so the last 14 days of the training file
serve as the test period.

## Approach
```mermaid
flowchart LR
    A[Raw Kaggle files] --> B[Clean + join<br/>src/data_prep.py]
    B --> C[30 features, all sales<br/>features ≥ 14 days old<br/>src/features.py]
    C --> D[2 baselines + RF,<br/>XGBoost, LightGBM<br/>src/models.py]
    D --> E[Validation:<br/>choose setup]
    E --> F[Test: once]
    F --> G[Stock simulation<br/>src/business_impact.py]
```

| Step | What | Detail |
|---|---|---|
| Split | time-based, never random | train until 2024-05-05 · validation 6–19 May · test 20 May – 2 June |
| Metric | Kaggle's weighted MAE (WMAE) + bias | weights reflect each product's importance to Rohlik |
| Baselines | seasonal naive, 4-week weekday mean | the bar any model has to clear |
| Models | Random Forest, XGBoost, LightGBM | same features, same rows, Kaggle weights as sample weights |
| Experiments | 8 on the validation weeks | algorithm, loss function, history length, feature groups ([log](docs/EXPERIMENT_LOG.md)) |
| Selection | fixed before the test | per algorithm, the lowest validation WMAE is refitted on train + validation and forecasts the test once |
| Business impact | daily stock = forecast + z × σ | σ from each model's own validation errors; 90 / 95 / 99% targets |

## What drove the result
![Validation experiments](docs/figures/experiments.png)

- **The training goal mattered as much as the algorithm.** Training on log(sales) made every model forecast 7–13% too low.
  Raw sales with a Tweedie loss removed most of the bias (LightGBM −7.6% → −1.8%) and lowered the error.
- **Price and discount are essential:** without them validation WMAE rises by 38%. `total_orders` adds only 2%.
- **More history helps:** three years instead of two lowered LightGBM's validation WMAE from 21.19 to 20.86.
- **The error is concentrated:** the worst 1% of series carry 17% of the weighted error, mostly fruit and vegetables with
  sudden demand jumps that 14-day-old features cannot see yet.

![WMAE by warehouse](docs/figures/wmae_by_warehouse.png)

## Business impact
![Business impact](docs/figures/business_impact.png)

With the same safety-stock rule and the same service target, the better forecast needs 9–15% less stock and leaves
33–36% less overstock at every target level, and it stocks out less often from a 90% target upwards (at 80–85% about
equally often). At 95%: overstock 68.0% → 45.0% of demand, stock-outs 7.1% → 6.7% of product-days.

## Interactive dashboard
**[Open the dashboard](https://claude.ai/artifact/PbHqxaNgJUYpuYjt8Smr4s)**: key figures, demand patterns, model
accuracy and stock impact, filterable by warehouse. Its tables are in [`dashboard/data/`](dashboard/data/) and are rebuilt
from the project results with `python scripts/make_dashboard_data.py` (see [`dashboard/README.md`](dashboard/README.md)).

## Repository structure
```
├── data/                  raw and processed data (not committed; see data/README.md)
├── dashboard/data/        summary tables behind the interactive dashboard
├── docs/
│   ├── PROJECT_CHARTER.md     question, objectives, hypotheses, split
│   ├── SOLUTION_DESIGN.md     model selection, architecture, metrics, experiment plan (T7)
│   ├── FEATURES.md            all 30 features and the leakage rule (T4)
│   ├── EXPERIMENT_LOG.md      every experiment and the final test (T9)
│   ├── AI_USAGE.md            AI usage declaration
│   └── figures/               charts used here and in the presentation
├── notebooks/
│   └── 00_full_analysis.ipynb   the complete CRISP-DM analysis, step by step (start here)
├── results/               experiment log, forecasts, scores (produced by src/train.py)
├── scripts/               data download, figures, dashboard tables
├── src/                   data_prep · features · baselines · metrics · models · train · business_impact
└── tests/                 metric and simulation tests
```

## Reproduce
```bash
pip install -r requirements.txt
bash scripts/download_data.sh     # needs a Kaggle login
python -m src.data_prep           # clean table
python -m src.features            # feature table
python -m src.train               # all experiments + final test (~1 hour)
python scripts/make_figures.py    # figures in docs/figures
python scripts/make_dashboard_data.py  # dashboard tables in dashboard/data
python -m pytest -q               # tests
```
Fixed random seeds: re-running gives the same numbers.

## Limitations
- **Own test period.** Kaggle's real test sales are not public.
- **Sales are not demand.** On days a product ran out, true demand was higher than recorded sales.
- **Known-in-advance inputs.** Prices, discounts and total orders for the forecast days are taken as given, as Kaggle provides them.
- **Safety stock assumes normal errors.** At a 95% target both policies stock out on about 7% of product-days, not 5%; empirical error quantiles would size it better.
- **No cost data.** Impact is in units and rates, not euros.
- **Not every combination tested.** XGBoost and Random Forest were not tried with three years of history.

## Context
Semester project in *Industrial Analytics* (IBS6, Furtwangen University, WS 2026/27, Prof. Frey-Luxemburger).
Project definition, business case and the first data exploration were done as a team of three
(Prince Kumar, Yash Sharma, Sahil Naik). This repository is my own end-to-end implementation of the pipeline,
models, evaluation and business impact.

## How this was built
Designed, supervised and validated by me; code written with AI coding assistance. Details: [`docs/AI_USAGE.md`](docs/AI_USAGE.md).

## License
Code: [MIT](LICENSE). Data: Kaggle competition rules (not included).
