# AI Dynamic Pricing and Demand Forecasting Tool

This project is a prototype for an AI-assisted dynamic pricing dashboard. The goal is to compare candidate ecommerce datasets, prepare a clean demand time series, train a forecasting/regression model, and later expose price/promotion simulations through Streamlit with Gemini-powered business recommendations.

## Current Data Sources

- `ecommerce_dataset.csv`: a compact, model-shaped CSV with normalized pricing, discount, promotion, stock, calendar-like, and target fields.
- `online_retail_II.xlsx`: a two-sheet invoice-line workbook. The preprocessing script converts it to `data/raw/online_retail_II.csv`.
- `olist_Brazillian_db/`: the Brazilian Olist marketplace database as multiple related CSV tables.

## Project Layout

```text
data/
  raw/
  processed/
models/
notebooks/
  data_preprocessing_walkthrough.ipynb
  train_model.ipynb
reports/
  figures/
scripts/
  preprocess_datasets.py
app.py
requirements.txt
```

## Preprocessing

Open and run this notebook if you want to follow the preprocessing step by step:

```text
notebooks/data_preprocessing_walkthrough.ipynb
```

Or run the same preprocessing as a script:

```bash
py -3 scripts/preprocess_datasets.py
```

Outputs include:

- `data/raw/online_retail_II.csv`
- `data/processed/*_daily_timeseries.csv`
- `reports/dataset_overview.csv`
- `reports/dataset_schema.csv`
- `reports/dataset_scorecard.csv`
- `reports/baseline_timeseries_tests.csv`
- `reports/dataset_selection_report.md`
- `reports/figures/*.png`

## Environment Notes

Use the `VScodeEnv` kernel in VS Code for notebooks. The app/modeling phase needs the packages listed in `requirements.txt`, including xgboost, streamlit, plotly, google-generativeai, and u8darts.
