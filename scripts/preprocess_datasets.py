from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ONLINE_XLSX = ROOT / "online_retail_II.xlsx"
ONLINE_CSV = RAW_DIR / "online_retail_II.csv"
ECOMMERCE_CSV = RAW_DIR / "ecommerce_dataset.csv"
OLIST_DIR = ROOT / "olist_Brazillian_db"


def ensure_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def convert_online_retail_xlsx(force: bool = False) -> int:
    """Convert the two-sheet Online Retail II workbook into one CSV."""
    if not ONLINE_XLSX.exists():
        raise FileNotFoundError(f"Missing workbook: {ONLINE_XLSX}")

    if ONLINE_CSV.exists() and not force and ONLINE_CSV.stat().st_mtime >= ONLINE_XLSX.stat().st_mtime:
        return 0

    wb = load_workbook(ONLINE_XLSX, read_only=True, data_only=True)
    rows_written = 0
    with ONLINE_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "source_sheet",
                "Invoice",
                "StockCode",
                "Description",
                "Quantity",
                "InvoiceDate",
                "Price",
                "Customer ID",
                "Country",
            ]
        )

        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            header = next(rows, None)
            if header is None:
                continue
            for row in rows:
                writer.writerow([ws.title, *row])
                rows_written += 1

    return rows_written


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path, **kwargs)


def load_olist_tables() -> dict[str, pd.DataFrame]:
    if not OLIST_DIR.exists():
        raise FileNotFoundError(f"Missing Olist folder: {OLIST_DIR}")

    tables: dict[str, pd.DataFrame] = {}
    for path in sorted(OLIST_DIR.glob("*.csv")):
        tables[path.stem] = pd.read_csv(path, low_memory=False)
    return tables


def dataframe_overview(name: str, df: pd.DataFrame, time_col: str | None = None) -> dict[str, object]:
    start = end = ""
    span_days = ""
    if time_col and time_col in df.columns:
        times = pd.to_datetime(df[time_col], errors="coerce")
        if times.notna().any():
            start = times.min().date().isoformat()
            end = times.max().date().isoformat()
            span_days = int((times.max() - times.min()).days)

    return {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells_pct": round(float(df.isna().sum().sum() / max(df.size, 1) * 100), 3),
        "time_column": time_col or "",
        "time_start": start,
        "time_end": end,
        "time_span_days": span_days,
        "numeric_columns": int(len(df.select_dtypes(include="number").columns)),
        "object_columns": int(len(df.select_dtypes(include="object").columns)),
    }


def schema_rows(name: str, df: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for col in df.columns:
        sample_value = ""
        non_null = df[col].dropna()
        if not non_null.empty:
            sample_value = str(non_null.iloc[0])[:120]
        rows.append(
            {
                "dataset": name,
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null": int(df[col].notna().sum()),
                "missing": int(df[col].isna().sum()),
                "missing_pct": round(float(df[col].isna().mean() * 100), 3),
                "unique_values": int(df[col].nunique(dropna=True)),
                "sample": sample_value,
            }
        )
    return rows


def build_ecommerce_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    ecommerce = df.copy()
    ecommerce["week"] = np.rint(ecommerce["Week_of_Year"] * 51).clip(0, 51).astype(int) + 1
    ecommerce["day"] = np.rint(ecommerce["Day_of_Week"] * 6).clip(0, 6).astype(int) + 1
    ecommerce["period_index"] = (ecommerce["week"] - 1) * 7 + ecommerce["day"]
    ecommerce["pseudo_date"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        ecommerce["period_index"] - 1,
        unit="D",
    )

    grouped = (
        ecommerce.groupby("pseudo_date")
        .agg(
            observations=("Target", "size"),
            target_positive_count=("Target", "sum"),
            target_positive_rate=("Target", "mean"),
            avg_price_norm=("Price", "mean"),
            avg_discount_norm=("Discount", "mean"),
            avg_previous_day_sales_norm=("Previous_Day_Sales", "mean"),
            promotion_rate=("Promotion", "mean"),
        )
        .reset_index()
        .sort_values("pseudo_date")
    )
    return grouped


def build_olist_timeseries(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = tables["olist_orders_dataset"].copy()
    items = tables["olist_order_items_dataset"].copy()
    products = tables["olist_products_dataset"].copy()
    translations = tables.get("product_category_name_translation", pd.DataFrame())

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce",
    )
    orders = orders[orders["order_status"].eq("delivered")].copy()

    item_orders = items.merge(
        orders[["order_id", "customer_id", "order_purchase_timestamp", "order_status"]],
        on="order_id",
        how="inner",
    ).merge(products[["product_id", "product_category_name"]], on="product_id", how="left")

    if not translations.empty:
        item_orders = item_orders.merge(translations, on="product_category_name", how="left")
    else:
        item_orders["product_category_name_english"] = item_orders["product_category_name"]

    item_orders["order_date"] = item_orders["order_purchase_timestamp"].dt.floor("D")
    item_orders["item_units"] = 1
    item_orders["item_revenue"] = item_orders["price"]

    daily = (
        item_orders.groupby("order_date")
        .agg(
            items_sold=("item_units", "sum"),
            orders=("order_id", "nunique"),
            revenue=("item_revenue", "sum"),
            avg_item_price=("price", "mean"),
            freight_value=("freight_value", "sum"),
            unique_products=("product_id", "nunique"),
            unique_categories=("product_category_name_english", "nunique"),
        )
        .reset_index()
        .sort_values("order_date")
    )

    return daily, item_orders


def build_online_retail_timeseries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    retail = df.copy()
    retail["InvoiceDate"] = pd.to_datetime(retail["InvoiceDate"], errors="coerce")
    retail["Invoice"] = retail["Invoice"].astype(str)
    retail["StockCode"] = retail["StockCode"].astype(str)
    retail["is_cancellation"] = retail["Invoice"].str.startswith("C", na=False) | retail["Quantity"].lt(0)
    retail["line_revenue"] = retail["Quantity"] * retail["Price"]

    clean = retail[
        retail["InvoiceDate"].notna()
        & retail["Quantity"].gt(0)
        & retail["Price"].gt(0)
        & ~retail["is_cancellation"]
    ].copy()
    clean["invoice_date"] = clean["InvoiceDate"].dt.floor("D")

    daily = (
        clean.groupby("invoice_date")
        .agg(
            quantity_sold=("Quantity", "sum"),
            invoice_lines=("Invoice", "size"),
            invoices=("Invoice", "nunique"),
            revenue=("line_revenue", "sum"),
            avg_unit_price=("Price", "mean"),
            unique_skus=("StockCode", "nunique"),
            unique_customers=("Customer ID", "nunique"),
            countries=("Country", "nunique"),
        )
        .reset_index()
        .sort_values("invoice_date")
    )
    return daily, clean


def fill_daily(df: pd.DataFrame, date_col: str, target_col: str) -> pd.Series:
    series = (
        df[[date_col, target_col]]
        .dropna()
        .assign(**{date_col: lambda frame: pd.to_datetime(frame[date_col])})
        .set_index(date_col)[target_col]
        .sort_index()
    )
    if series.empty:
        return series
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
    return series.reindex(full_index, fill_value=0)


def baseline_test(name: str, df: pd.DataFrame, date_col: str, target_col: str) -> dict[str, object]:
    y = fill_daily(df, date_col, target_col).astype(float)
    if len(y) < 30:
        return {
            "dataset": name,
            "target": target_col,
            "days": len(y),
            "test_days": 0,
            "weekly_naive_mae": np.nan,
            "weekly_naive_rmse": np.nan,
            "weekly_naive_smape_pct": np.nan,
        }

    split = int(len(y) * 0.8)
    actual = y.iloc[split:]
    preds = []
    values = y.to_numpy()
    for idx in range(split, len(values)):
        lag = idx - 7
        preds.append(values[lag] if lag >= 0 else values[idx - 1])
    pred = pd.Series(preds, index=actual.index)
    errors = actual - pred
    denom = (actual.abs() + pred.abs()) / 2
    smape = (errors.abs() / denom.replace(0, np.nan)).mean() * 100

    return {
        "dataset": name,
        "target": target_col,
        "days": len(y),
        "test_days": len(actual),
        "target_mean": round(float(y.mean()), 3),
        "target_std": round(float(y.std()), 3),
        "weekly_naive_mae": round(float(errors.abs().mean()), 3),
        "weekly_naive_rmse": round(float(np.sqrt(np.mean(np.square(errors)))), 3),
        "weekly_naive_smape_pct": round(float(smape), 3),
    }


def plot_timeseries(
    name: str,
    df: pd.DataFrame,
    date_col: str,
    metrics: Iterable[str],
    output_path: Path,
) -> None:
    metrics = [metric for metric in metrics if metric in df.columns]
    if not metrics:
        return

    plot_df = df.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col])
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 3.2 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]

    for axis, metric in zip(axes, metrics):
        axis.plot(plot_df[date_col], plot_df[metric], linewidth=1.3)
        axis.set_title(f"{name}: {metric}")
        axis.grid(True, alpha=0.25)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_normalized_comparison(series_specs: list[tuple[str, pd.DataFrame, str, str]]) -> None:
    fig, axis = plt.subplots(figsize=(12, 5))
    for name, df, date_col, target_col in series_specs:
        y = fill_daily(df, date_col, target_col).astype(float)
        if y.empty:
            continue
        denom = y.max() - y.min()
        normalized = (y - y.min()) / denom if denom else y * 0
        axis.plot(range(len(normalized)), normalized.to_numpy(), label=name, linewidth=1.2)

    axis.set_title("Normalized Demand Proxy Comparison")
    axis.set_xlabel("Relative day index")
    axis.set_ylabel("Normalized demand proxy")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "dataset_time_series_comparison.png", dpi=160)
    plt.close(fig)


def score_dataset(
    dataset: str,
    rows: int,
    time_span_days: int,
    has_calendar_timestamp: bool,
    has_real_price: bool,
    demand_signal: str,
    has_product_granularity: bool,
    has_discount_or_promo: bool,
    cleaning_quality_score: int,
    recommended_use: str,
) -> dict[str, object]:
    row_score = min(10, int(np.log10(max(rows, 1)) * 2))
    span_score = min(10, int(time_span_days / 75)) if time_span_days else 0
    demand_score = {"direct_quantity": 15, "item_count_proxy": 10, "binary_target_proxy": 6}.get(demand_signal, 0)
    score = (
        (20 if has_calendar_timestamp else 0)
        + (15 if has_real_price else 0)
        + demand_score
        + (10 if has_product_granularity else 0)
        + (10 if has_discount_or_promo else 0)
        + row_score
        + span_score
        + cleaning_quality_score
    )
    return {
        "dataset": dataset,
        "score": score,
        "rows": rows,
        "time_span_days": time_span_days,
        "calendar_timestamp": has_calendar_timestamp,
        "real_price": has_real_price,
        "demand_signal": demand_signal,
        "product_granularity": has_product_granularity,
        "discount_or_promo_features": has_discount_or_promo,
        "cleaning_quality_score": cleaning_quality_score,
        "recommended_use": recommended_use,
    }


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return ""
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in df[columns].iterrows():
        rows.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return "\n".join(rows)


def write_report(
    overview: pd.DataFrame,
    scorecard: pd.DataFrame,
    baseline: pd.DataFrame,
    online_raw: pd.DataFrame,
) -> None:
    cancellation_rate = float(
        (
            online_raw["Invoice"].astype(str).str.startswith("C", na=False)
            | online_raw["Quantity"].lt(0)
        ).mean()
        * 100
    )
    report = f"""# Dataset Selection Report

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## What Was Created

- Converted `online_retail_II.xlsx` into `data/raw/online_retail_II.csv`.
- Loaded Ecommerce, Online Retail II, and all Olist CSV tables with pandas.
- Generated schema and overview tables under `reports/`.
- Built daily time-series CSVs under `data/processed/`.
- Saved time-series figures under `reports/figures/`.

## Dataset Structures

{markdown_table(overview, ["dataset", "rows", "columns", "missing_cells_pct", "time_column", "time_start", "time_end", "time_span_days"])}

## Key Differences

- `ecommerce_dataset.csv` is already model-shaped: one flat table with normalized price, discount, promotion, stock, previous-sales, weather, week, category, and `Target`. Its downside is that it has no true transaction date, no product/customer identifiers, and the target looks like a binary outcome rather than demand volume.
- `online_retail_II` is an invoice-line transactional dataset. It has real timestamps, unit price, SKU, quantity, country, invoice, and customer id. It is strong for demand and revenue time series, but it needs cleaning because returns/cancellations are present. In this run, about {cancellation_rate:.2f}% of raw rows were cancellation-like.
- `olist_Brazillian_db` is a relational marketplace dataset. Demand must be assembled by joining orders, order items, products, customers, payments, reviews, and sellers. It has real order dates and prices, category metadata, delivery data, and review/payment context, but no explicit discount or marketing fields.

## Decision Scorecard

{markdown_table(scorecard.sort_values("score", ascending=False), ["dataset", "score", "rows", "time_span_days", "demand_signal", "discount_or_promo_features", "recommended_use"])}

## Baseline Time-Series Demo

The baseline test uses a weekly naive forecast: each test day is predicted by the value from seven days earlier. This is not the final model; it is a quick sanity check for whether the dataset behaves like a forecastable time series.

{markdown_table(baseline, ["dataset", "target", "days", "test_days", "target_mean", "weekly_naive_mae", "weekly_naive_smape_pct"])}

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
"""
    (REPORTS_DIR / "dataset_selection_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and compare the project datasets.")
    parser.add_argument(
        "--force-online-conversion",
        action="store_true",
        help="Rebuild data/raw/online_retail_II.csv even if it is up to date.",
    )
    parser.add_argument("--skip-plots", action="store_true", help="Skip PNG generation.")
    args = parser.parse_args()

    ensure_dirs()
    converted_rows = convert_online_retail_xlsx(force=args.force_online_conversion)
    if converted_rows:
        print(f"Converted Online Retail II workbook to CSV with {converted_rows:,} rows.")
    else:
        print("Online Retail II CSV already exists and is up to date.")

    ecommerce = read_csv(ECOMMERCE_CSV)
    online = read_csv(ONLINE_CSV, low_memory=False)
    online["InvoiceDate"] = pd.to_datetime(online["InvoiceDate"], errors="coerce")
    olist_tables = load_olist_tables()

    overview_rows: list[dict[str, object]] = [
        dataframe_overview("ecommerce_dataset", ecommerce),
        dataframe_overview("online_retail_II", online, "InvoiceDate"),
    ]
    schema: list[dict[str, object]] = []
    schema.extend(schema_rows("ecommerce_dataset", ecommerce))
    schema.extend(schema_rows("online_retail_II", online))

    for table_name, table in olist_tables.items():
        time_col = "order_purchase_timestamp" if table_name == "olist_orders_dataset" else None
        overview_rows.append(dataframe_overview(table_name, table, time_col))
        schema.extend(schema_rows(table_name, table))

    overview = pd.DataFrame(overview_rows)
    schema_df = pd.DataFrame(schema)
    overview.to_csv(REPORTS_DIR / "dataset_overview.csv", index=False)
    schema_df.to_csv(REPORTS_DIR / "dataset_schema.csv", index=False)

    ecommerce_ts = build_ecommerce_timeseries(ecommerce)
    olist_ts, olist_item_features = build_olist_timeseries(olist_tables)
    online_ts, online_clean = build_online_retail_timeseries(online)

    ecommerce_ts.to_csv(PROCESSED_DIR / "ecommerce_pseudo_daily_timeseries.csv", index=False)
    olist_ts.to_csv(PROCESSED_DIR / "olist_daily_timeseries.csv", index=False)
    online_ts.to_csv(PROCESSED_DIR / "online_retail_daily_timeseries.csv", index=False)

    olist_item_features[
        [
            "order_id",
            "order_date",
            "product_id",
            "product_category_name_english",
            "seller_id",
            "price",
            "freight_value",
            "item_units",
            "item_revenue",
        ]
    ].to_csv(PROCESSED_DIR / "olist_order_item_features.csv", index=False)

    online_clean[
        [
            "source_sheet",
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID",
            "Country",
            "line_revenue",
        ]
    ].to_csv(PROCESSED_DIR / "online_retail_clean_sales.csv", index=False)

    baseline = pd.DataFrame(
        [
            baseline_test("ecommerce_dataset", ecommerce_ts, "pseudo_date", "target_positive_count"),
            baseline_test("olist_Brazillian_db", olist_ts, "order_date", "items_sold"),
            baseline_test("online_retail_II", online_ts, "invoice_date", "quantity_sold"),
        ]
    )
    baseline.to_csv(REPORTS_DIR / "baseline_timeseries_tests.csv", index=False)

    scorecard = pd.DataFrame(
        [
            score_dataset(
                "online_retail_II",
                rows=len(online),
                time_span_days=int((online["InvoiceDate"].max() - online["InvoiceDate"].min()).days),
                has_calendar_timestamp=True,
                has_real_price=True,
                demand_signal="direct_quantity",
                has_product_granularity=True,
                has_discount_or_promo=False,
                cleaning_quality_score=6,
                recommended_use="Main demand/revenue forecasting dataset",
            ),
            score_dataset(
                "olist_Brazillian_db",
                rows=sum(len(table) for table in olist_tables.values()),
                time_span_days=int(
                    (
                        pd.to_datetime(
                            olist_tables["olist_orders_dataset"]["order_purchase_timestamp"],
                            errors="coerce",
                        ).max()
                        - pd.to_datetime(
                            olist_tables["olist_orders_dataset"]["order_purchase_timestamp"],
                            errors="coerce",
                        ).min()
                    ).days
                ),
                has_calendar_timestamp=True,
                has_real_price=True,
                demand_signal="item_count_proxy",
                has_product_granularity=True,
                has_discount_or_promo=False,
                cleaning_quality_score=8,
                recommended_use="Marketplace/category-level second track",
            ),
            score_dataset(
                "ecommerce_dataset",
                rows=len(ecommerce),
                time_span_days=int((ecommerce_ts["pseudo_date"].max() - ecommerce_ts["pseudo_date"].min()).days),
                has_calendar_timestamp=False,
                has_real_price=False,
                demand_signal="binary_target_proxy",
                has_product_granularity=False,
                has_discount_or_promo=True,
                cleaning_quality_score=8,
                recommended_use="Small pricing UI sandbox, not main training data",
            ),
        ]
    ).sort_values("score", ascending=False)
    scorecard.to_csv(REPORTS_DIR / "dataset_scorecard.csv", index=False)

    if not args.skip_plots:
        plot_timeseries(
            "Ecommerce pseudo series",
            ecommerce_ts,
            "pseudo_date",
            ["target_positive_count", "target_positive_rate", "avg_discount_norm"],
            FIGURES_DIR / "ecommerce_pseudo_daily_timeseries.png",
        )
        plot_timeseries(
            "Olist",
            olist_ts,
            "order_date",
            ["items_sold", "revenue", "avg_item_price"],
            FIGURES_DIR / "olist_daily_timeseries.png",
        )
        plot_timeseries(
            "Online Retail II",
            online_ts,
            "invoice_date",
            ["quantity_sold", "revenue", "avg_unit_price"],
            FIGURES_DIR / "online_retail_daily_timeseries.png",
        )
        plot_normalized_comparison(
            [
                ("Ecommerce", ecommerce_ts, "pseudo_date", "target_positive_count"),
                ("Olist", olist_ts, "order_date", "items_sold"),
                ("Online Retail II", online_ts, "invoice_date", "quantity_sold"),
            ]
        )

    write_report(overview, scorecard, baseline, online)

    print("\nGenerated files:")
    for path in [
        ONLINE_CSV,
        REPORTS_DIR / "dataset_overview.csv",
        REPORTS_DIR / "dataset_schema.csv",
        REPORTS_DIR / "dataset_scorecard.csv",
        REPORTS_DIR / "baseline_timeseries_tests.csv",
        REPORTS_DIR / "dataset_selection_report.md",
        PROCESSED_DIR / "ecommerce_pseudo_daily_timeseries.csv",
        PROCESSED_DIR / "olist_daily_timeseries.csv",
        PROCESSED_DIR / "online_retail_daily_timeseries.csv",
    ]:
        print(f"- {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
