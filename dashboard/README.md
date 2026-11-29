# Dashboard

Interactive dashboard: https://claude.ai/artifact/PbHqxaNgJUYpuYjt8Smr4s

It shows the project's results in one page, filterable by warehouse:

- **Key figures** on the test weeks (20 May – 2 June 2024): LightGBM error, improvement over the best baseline, bias,
  and the stock simulation at a 95% service target.
- **Demand:** units sold per week, the weekday rhythm, and how discounts lift sales by category.
- **Forecast accuracy:** test error by model, actual vs forecast per day, every validation experiment, and the error by
  category and weekday.
- **Business impact:** stock-outs against overstock for six service-level targets, and the overstock reduction by
  category.

## Data
The dashboard reads the ten tables in `data/`. They are summaries; no raw Kaggle rows are included.

| File | Content |
|---|---|
| `overview.csv` | rows, series, products and date range of the cleaned data |
| `weekly_units.csv` | units sold per full week, per warehouse and in total |
| `weekday_index.csv` | sales by weekday relative to each product's median (average weekday = 100) |
| `discount_lift.csv` | median sales on discount days ÷ days without a discount, by category |
| `model_scores.csv` | test WMAE, bias and improvement vs the weekday-mean baseline, by model and warehouse |
| `test_daily.csv` | actual, LightGBM and baseline units per day in the test weeks |
| `experiments.csv` | validation WMAE and bias of experiments E1–E5 |
| `error_by_group.csv` | test WMAE by category and weekday, LightGBM vs baseline |
| `stock_impact.csv` | stock-out rate, fill rate and overstock at 80–99% service targets |
| `impact_by_category.csv` | overstock at a 95% target by category, for both stock policies |

Rebuild them from the project results (after `python -m src.train`):

```bash
python scripts/make_dashboard_data.py
```
