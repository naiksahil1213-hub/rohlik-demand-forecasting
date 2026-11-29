# Feature documentation (course task T4)

Built by `src/features.py`. 30 features per row (one row = one product-warehouse series on one day).

**Leakage rule:** every feature built from past sales or prices is at least **14 days old** for the target day,
so the same features are known on the forecast day for every day of a 14-day horizon.
Features in the "known in advance" groups use the target day itself, as Kaggle provides them for the forecast period.

| # | Feature | Group | Definition | Why |
|---|---|---|---|---|
| 1 | `unique_id` | identity | product-warehouse series ID | lets one global model tell series apart |
| 2–6 | `warehouse_code`, `L1_code` … `L4_code` | identity | integer codes of warehouse and category levels 1–4 | similar products share patterns |
| 7 | `lag_14` | past sales | sales 14 days earlier (same weekday) | most recent same-weekday value |
| 8 | `lag_21` | past sales | sales 21 days earlier | |
| 9 | `lag_28` | past sales | sales 28 days earlier | |
| 10 | `lag_35` | past sales | sales 35 days earlier | |
| 11 | `lag_364` | past sales | sales 364 days earlier (same weekday last year) | yearly seasonality |
| 12 | `weekday_mean_4w` | past sales | mean of lags 14, 21, 28, 35 | stable weekly level; the strongest feature |
| 13 | `mean_14d` | past sales | mean of the 14 days ending 14 days before | recent level |
| 14 | `mean_56d` | past sales | mean of the 56 days ending 14 days before | longer level |
| 15 | `std_56d` | past sales | standard deviation over the same 56 days | volatility |
| 16 | `offered_share_56d` | past sales | share of those 56 days the product had a row (was offered) | intermittency |
| 17 | `sell_price_main` | known in advance | price on the target day | price effect |
| 18 | `max_discount` | known in advance | biggest of the 7 discount types on the target day | discounts above ~10% multiply sales |
| 19 | `price_ratio` | known in advance | price ÷ median price of the 56 days ending 14 days before | price relative to normal |
| 20 | `total_orders` | known in advance | warehouse orders on the target day (given by Kaggle) | overall demand level (in practice a forecast itself) |
| 21 | `day_of_week` | calendar | 0 = Monday … 6 = Sunday | weekly rhythm (Friday peak) |
| 22 | `day_of_month` | calendar | 1–31 | pay-day and month-end effects |
| 23 | `month` | calendar | 1–12 | yearly season (summer dip) |
| 24 | `week_of_year` | calendar | ISO week | yearly season, finer |
| 25 | `holiday` | calendar | public holiday in the warehouse's country | |
| 26 | `shops_closed` | calendar | shops closed that day | demand drops, then catch-up |
| 27 | `school_holidays` | calendar | school holidays | |
| 28 | `winter_school_holidays` | calendar | winter school holidays | |
| 29 | `days_to_closure` | calendar | days until the next shops-closed day (cap 30) | stocking up before closures |
| 30 | `days_since_closure` | calendar | days since the last shops-closed day (cap 30) | catch-up after closures |

**Missing values:** a product with no row on a lag day was not offered; the lag stays missing (NaN), never 0.
All three models handle missing values natively.
