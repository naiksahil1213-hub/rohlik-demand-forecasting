# Data

Source: Kaggle competition "Rohlik Sales Forecasting Challenge v2" (Rohlik Group, Czech online grocer).
https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2

Files used: `sales_train.csv`, `inventory.csv`, `calendar.csv`, `test_weights.csv`.

Not used: Kaggle's `sales_test.csv` and `solution.csv`. The competition's real test sales are not public
(`solution.csv` contains only zeros), so this project uses the last 14 days of `sales_train.csv` as its test period.

The raw files are not committed. To get them:
1. Accept the competition rules once on the Kaggle page.
2. Log in to the Kaggle CLI once: `pip install kaggle`, then `kaggle auth login`.
3. Run `bash scripts/download_data.sh` from the repo root.
