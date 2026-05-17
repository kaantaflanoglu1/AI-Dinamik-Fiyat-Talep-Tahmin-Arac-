# Dataset Selection Report

Generated: 2026-05-17 17:13:13

## What Was Created

- Converted `online_retail_II.xlsx` into `data/raw/online_retail_II.csv`.
- Loaded Ecommerce, Online Retail II, and all Olist CSV tables with pandas.
- Generated schema and overview tables under `reports/`.
- Built daily time-series CSVs under `data/processed/`.
- Saved time-series figures under `reports/figures/`.

## Dataset Structures

| dataset | rows | columns | missing_cells_pct | time_column | time_start | time_end | time_span_days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecommerce_dataset | 2000 | 11 | 0.0 |  |  |  |  |
| online_retail_II | 1067371 | 9 | 2.575 | InvoiceDate | 2009-12-01 | 2011-12-09 | 738 |
| olist_customers_dataset | 99441 | 5 | 0.0 |  |  |  |  |
| olist_geolocation_dataset | 1000163 | 5 | 0.0 |  |  |  |  |
| olist_order_items_dataset | 112650 | 7 | 0.0 |  |  |  |  |
| olist_order_payments_dataset | 103886 | 5 | 0.0 |  |  |  |  |
| olist_order_reviews_dataset | 99224 | 7 | 21.006 |  |  |  |  |
| olist_orders_dataset | 99441 | 8 | 0.617 | order_purchase_timestamp | 2016-09-04 | 2018-10-17 | 772 |
| olist_products_dataset | 32951 | 9 | 0.825 |  |  |  |  |
| olist_sellers_dataset | 3095 | 4 | 0.0 |  |  |  |  |
| product_category_name_translation | 71 | 2 | 0.0 |  |  |  |  |

## Key Differences

- `ecommerce_dataset.csv` is already model-shaped: one flat table with normalized price, discount, promotion, stock, previous-sales, weather, week, category, and `Target`. Its downside is that it has no true transaction date, no product/customer identifiers, and the target looks like a binary outcome rather than demand volume.
- `online_retail_II` is an invoice-line transactional dataset. It has real timestamps, unit price, SKU, quantity, country, invoice, and customer id. It is strong for demand and revenue time series, but it needs cleaning because returns/cancellations are present. In this run, about 2.15% of raw rows were cancellation-like.
- `olist_Brazillian_db` is a relational marketplace dataset. Demand must be assembled by joining orders, order items, products, customers, payments, reviews, and sellers. It has real order dates and prices, category metadata, delivery data, and review/payment context, but no explicit discount or marketing fields.

## Decision Scorecard

| dataset | score | rows | time_span_days | demand_signal | discount_or_promo_features | recommended_use |
| --- | --- | --- | --- | --- | --- | --- |
| online_retail_II | 85 | 1067371 | 738 | direct_quantity | False | Main demand/revenue forecasting dataset |
| olist_Brazillian_db | 83 | 1550922 | 772 | item_count_proxy | False | Marketplace/category-level second track |
| ecommerce_dataset | 34 | 2000 | 363 | binary_target_proxy | True | Small pricing UI sandbox, not main training data |

## Baseline Time-Series Demo

The baseline test uses a weekly naive forecast: each test day is predicted by the value from seven days earlier. This is not the final model; it is a quick sanity check for whether the dataset behaves like a forecastable time series.

| dataset | target | days | test_days | target_mean | weekly_naive_mae | weekly_naive_smape_pct |
| --- | --- | --- | --- | --- | --- | --- |
| ecommerce_dataset | target_positive_count | 364 | 73 | 0.566 | 0.685 | 146.809 |
| olist_Brazillian_db | items_sold | 714 | 143 | 154.338 | 59.077 | 26.803 |
| online_retail_II | quantity_sold | 739 | 148 | 15453.728 | 6451.736 | 35.635 |

## Recommendation

Use `online_retail_II` as the first main training dataset if the goal is demand and revenue forecasting. It has the cleanest direct demand target (`Quantity`), real prices, SKU granularity, and a two-year time axis.

Use Olist as the second track if you want the demo to feel like a marketplace business case. It is excellent for category-level forecasting and richer business storytelling, but demand is an item-count proxy rather than a direct quantity field.

Keep `ecommerce_dataset.csv` as a small UI/pricing sandbox. It has discount and promotion features that the other two lack, but because it is normalized and not truly time-stamped, it is weaker as the main forecasting dataset.

## Hybrid Path

Do not merge the three datasets row-by-row. Their periods, countries, currencies, schemas, and target definitions differ. A practical hybrid design is to transform each dataset into a shared daily feature schema:

- `date`
- `dataset_name`
- `product_or_category`
- `price`
- `discount_or_promo_proxy`
- `demand`
- `revenue`
- calendar features such as day of week, week of year, month, and holiday flags

Then train either separate models per dataset or one XGBoost model with `dataset_name` as a categorical/domain feature. For Darts, start with one clean daily target series, then add covariates after the first baseline works.
