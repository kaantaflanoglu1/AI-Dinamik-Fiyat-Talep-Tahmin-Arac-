from __future__ import annotations

from pathlib import Path
import math
import zlib

import numpy as np
import pandas as pd


PRODUCT_DAILY_PATH = Path("data/processed/online_retail_daily_product_features.csv")
DAILY_TOTALS_PATH = Path("data/processed/online_retail_daily_timeseries.csv")
ROUTING_PATH = Path("reports/global_active180_routing_decisions.csv")
VALIDATION_PATH = Path("reports/global_active180_routed_validation_metrics.csv")
FEATURE_GROUP_PATH = Path("reports/global_active180_feature_group_importance.csv")
THREE_FORECASTS_PATH = Path("reports/global_active180_q90_spike_leakage_safe_three_forecasts_with_original_residuals.csv")

SERVICE_STOCK_CODES = {"POST", "DOT", "M", "C2", "BANK CHARGES", "AMAZONFEE"}

CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Bags & Storage", ("BAG", "LUNCHBAG", "SHOPPER", "STORAGE", "BOX", "BASKET", "HOLDER")),
    ("Kitchen & Dining", ("MUG", "CUP", "PLATE", "BOWL", "TEA", "CAKE", "CUTLERY", "TRAY", "NAPKIN", "DOILY")),
    ("Home Decor", ("HEART", "SIGN", "FRAME", "CANDLE", "LIGHT", "LAMP", "DOORMAT", "VASE", "CLOCK", "WALL")),
    ("Party & Gifts", ("PARTY", "GIFT", "RIBBON", "WRAP", "CARD", "BUNTING", "BALLOON", "TAG")),
    ("Seasonal", ("CHRISTMAS", "EASTER", "HALLOWEEN", "VALENTINE", "SNOW", "TREE", "STAR")),
    ("Stationery", ("PENCIL", "PEN", "NOTEBOOK", "STICKER", "MAGNET", "CLIP", "TAPE")),
    ("Bath & Beauty", ("BATH", "SOAP", "TOWEL", "WASHBAG", "COSMETIC", "MIRROR")),
    ("Garden & Outdoor", ("GARDEN", "HERB", "PLANT", "PARASOL", "PICNIC", "SEED")),
    ("Kids & Toys", ("TOY", "DOLL", "GAME", "PUZZLE", "TEDDY", "CHILD", "BABY")),
]

CATEGORY_COST_RATIO = {
    "Bags & Storage": 0.58,
    "Kitchen & Dining": 0.55,
    "Home Decor": 0.52,
    "Party & Gifts": 0.50,
    "Seasonal": 0.49,
    "Stationery": 0.46,
    "Bath & Beauty": 0.57,
    "Garden & Outdoor": 0.54,
    "Kids & Toys": 0.53,
    "General Merchandise": 0.56,
    "Operational Fees": 0.70,
}

CATEGORY_ELASTICITY = {
    "Bags & Storage": -1.10,
    "Kitchen & Dining": -0.92,
    "Home Decor": -0.78,
    "Party & Gifts": -1.28,
    "Seasonal": -1.42,
    "Stationery": -1.05,
    "Bath & Beauty": -0.86,
    "Garden & Outdoor": -1.18,
    "Kids & Toys": -1.24,
    "General Merchandise": -1.00,
    "Operational Fees": -0.20,
}


def stable_fraction(value: object) -> float:
    """Return a deterministic 0..1 value for demo-only variation."""
    checksum = zlib.crc32(str(value).encode("utf-8"))
    return checksum / 0xFFFFFFFF


def safe_pct_change(current: pd.Series, previous: pd.Series) -> pd.Series:
    previous_safe = previous.replace(0, np.nan)
    return ((current - previous) / previous_safe).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def categorize_product(description: object, stock_code: object = "") -> str:
    code = str(stock_code).upper()
    text = str(description).upper()
    if code in SERVICE_STOCK_CODES or "POSTAGE" in text or "MANUAL" in text:
        return "Operational Fees"
    for category, keywords in CATEGORY_RULES:
        if any(keyword in text for keyword in keywords):
            return category
    return "General Merchandise"


def is_sellable_product(stock_code: object, description: object) -> bool:
    category = categorize_product(description, stock_code)
    return category != "Operational Fees"


def load_product_daily(root: Path) -> pd.DataFrame:
    path = root / PRODUCT_DAILY_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing product feature table: {path}")

    df = pd.read_csv(path, low_memory=False)
    df["StockCode"] = df["StockCode"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    numeric_cols = ["quantity_sold", "revenue", "invoice_lines", "invoices", "unique_customers", "avg_unit_price"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["description"] = df["description"].fillna("Unknown product").astype(str)
    return df.sort_values(["StockCode", "date"]).reset_index(drop=True)


def load_daily_totals(root: Path) -> pd.DataFrame:
    path = root / DAILY_TOTALS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing daily totals table: {path}")

    df = pd.read_csv(path)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df.sort_values("invoice_date").reset_index(drop=True)


def load_route_metrics(root: Path) -> pd.DataFrame:
    routing_path = root / ROUTING_PATH
    validation_path = root / VALIDATION_PATH

    if routing_path.exists():
        routing = pd.read_csv(routing_path)
        routing["StockCode"] = routing["StockCode"].astype(str)
    else:
        routing = pd.DataFrame(columns=["StockCode", "route_model"])

    if validation_path.exists():
        validation = pd.read_csv(validation_path)
        validation["StockCode"] = validation["StockCode"].astype(str)
    else:
        validation = pd.DataFrame(columns=["StockCode", "xgb_smape", "routed_mae"])

    if routing.empty:
        return validation
    if validation.empty:
        return routing
    return routing.merge(validation, on="StockCode", how="left", suffixes=("", "_validation"))


def load_feature_group_importance(root: Path) -> pd.DataFrame:
    path = root / FEATURE_GROUP_PATH
    if not path.exists():
        return pd.DataFrame(columns=["feature_group", "total_importance", "importance_share", "features_used"])
    return pd.read_csv(path)


def load_three_forecasts(root: Path) -> pd.DataFrame:
    columns = [
        "StockCode",
        "description",
        "forecast_date",
        "forecast_day",
        "expected_forecast",
        "high_demand_forecast",
        "simulated_volatile_demand",
        "residual_sim_q10",
        "residual_sim_q50",
        "residual_sim_q90",
        "residual_count",
        "residual_source",
        "scenario",
    ]
    path = root / THREE_FORECASTS_PATH
    if not path.exists():
        return pd.DataFrame(columns=columns)

    df = pd.read_csv(path)
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
    df["StockCode"] = df["StockCode"].astype(str)
    df["forecast_date"] = pd.to_datetime(df["forecast_date"], errors="coerce")
    numeric_cols = [
        "forecast_day",
        "expected_forecast",
        "high_demand_forecast",
        "simulated_volatile_demand",
        "residual_sim_q10",
        "residual_sim_q50",
        "residual_sim_q90",
        "residual_count",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    text_cols = ["description", "residual_source", "scenario"]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str)
    return df[columns].dropna(subset=["forecast_date"]).sort_values(["StockCode", "forecast_date"]).reset_index(drop=True)


def _recent_group(product_daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    window = product_daily[product_daily["date"].between(start, end)]
    if window.empty:
        return pd.DataFrame(columns=["StockCode", "demand", "revenue", "customers", "avg_price"])
    grouped = (
        window.groupby("StockCode", as_index=False)
        .agg(
            demand=("quantity_sold", "sum"),
            revenue=("revenue", "sum"),
            customers=("unique_customers", "sum"),
            avg_price=("avg_unit_price", "mean"),
        )
    )
    return grouped


def build_catalog(product_daily: pd.DataFrame, route_metrics: pd.DataFrame) -> pd.DataFrame:
    latest_date = product_daily["date"].max()
    recent_start = latest_date - pd.Timedelta(days=29)
    previous_start = latest_date - pd.Timedelta(days=59)
    previous_end = latest_date - pd.Timedelta(days=30)

    last_rows = product_daily.sort_values("date").groupby("StockCode", as_index=False).tail(1)
    summary = (
        product_daily.groupby("StockCode", as_index=False)
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            active_days=("date", "nunique"),
            total_demand=("quantity_sold", "sum"),
            total_revenue=("revenue", "sum"),
            avg_price=("avg_unit_price", "mean"),
            product_name=("description", "last"),
        )
    )

    recent = _recent_group(product_daily, recent_start, latest_date).rename(
        columns={
            "demand": "recent_demand_30",
            "revenue": "recent_revenue_30",
            "customers": "recent_customers_30",
            "avg_price": "recent_avg_price",
        }
    )
    previous = _recent_group(product_daily, previous_start, previous_end).rename(
        columns={
            "demand": "previous_demand_30",
            "revenue": "previous_revenue_30",
            "customers": "previous_customers_30",
            "avg_price": "previous_avg_price",
        }
    )

    catalog = summary.merge(
        last_rows[["StockCode", "avg_unit_price", "description"]].rename(
            columns={"avg_unit_price": "current_price", "description": "latest_description"}
        ),
        on="StockCode",
        how="left",
    )
    catalog = catalog.merge(recent, on="StockCode", how="left").merge(previous, on="StockCode", how="left")
    if not route_metrics.empty:
        route_cols = [
            col
            for col in [
                "StockCode",
                "route_model",
                "route_status",
                "avg_weekly_sales",
                "xgb_smape",
                "routed_mae",
                "routed_smape",
            ]
            if col in route_metrics.columns
        ]
        catalog = catalog.merge(route_metrics[route_cols].drop_duplicates("StockCode"), on="StockCode", how="left")

    fill_zero_cols = [
        "recent_demand_30",
        "recent_revenue_30",
        "recent_customers_30",
        "previous_demand_30",
        "previous_revenue_30",
        "previous_customers_30",
    ]
    for col in fill_zero_cols:
        catalog[col] = catalog[col].fillna(0.0)

    catalog["product_name"] = catalog["product_name"].fillna(catalog["latest_description"]).astype(str).str.title()
    catalog["category"] = [
        categorize_product(description, stock_code)
        for description, stock_code in zip(catalog["product_name"], catalog["StockCode"])
    ]
    catalog["is_sellable"] = [
        is_sellable_product(stock_code, description)
        for description, stock_code in zip(catalog["product_name"], catalog["StockCode"])
    ]
    catalog["is_recently_active"] = catalog["last_date"].ge(latest_date - pd.Timedelta(days=120))
    catalog["is_model_ready"] = catalog.get("route_model", pd.Series(index=catalog.index, dtype=object)).notna()
    catalog["current_price"] = catalog["current_price"].replace(0, np.nan).fillna(catalog["avg_price"]).clip(lower=0.01)
    catalog["avg_price"] = catalog["avg_price"].replace(0, np.nan).fillna(catalog["current_price"]).clip(lower=0.01)
    catalog["revenue_growth_30"] = safe_pct_change(catalog["recent_revenue_30"], catalog["previous_revenue_30"])
    catalog["demand_growth_30"] = safe_pct_change(catalog["recent_demand_30"], catalog["previous_demand_30"])
    catalog["calendar_days"] = (catalog["last_date"] - catalog["first_date"]).dt.days.add(1).clip(lower=1)
    catalog["mean_daily_demand"] = catalog["total_demand"] / catalog["calendar_days"]
    catalog["baseline_demand_30"] = np.maximum(catalog["recent_demand_30"], catalog["mean_daily_demand"] * 30.0 * 0.85)

    cost_ratios = []
    elasticities = []
    for stock_code, category in zip(catalog["StockCode"], catalog["category"]):
        jitter = stable_fraction(stock_code) - 0.5
        cost_ratio = CATEGORY_COST_RATIO.get(category, CATEGORY_COST_RATIO["General Merchandise"]) + jitter * 0.08
        elasticity = CATEGORY_ELASTICITY.get(category, CATEGORY_ELASTICITY["General Merchandise"]) + jitter * 0.28
        cost_ratios.append(float(np.clip(cost_ratio, 0.38, 0.78)))
        elasticities.append(float(np.clip(elasticity, -1.75, -0.20)))

    catalog["unit_cost"] = catalog["current_price"] * cost_ratios
    catalog["margin_rate"] = ((catalog["current_price"] - catalog["unit_cost"]) / catalog["current_price"]).clip(0.05, 0.75)
    catalog["min_margin_rate"] = (catalog["margin_rate"] - 0.08).clip(0.15, 0.45)
    catalog["elasticity"] = elasticities
    catalog["confidence"] = catalog.apply(_estimate_confidence, axis=1)
    return catalog.sort_values("total_revenue", ascending=False).reset_index(drop=True)


def _estimate_confidence(row: pd.Series) -> float:
    history_score = min(float(row.get("active_days", 0.0)) / 520.0, 1.0) * 0.14
    route_score = 0.06 if pd.notna(row.get("route_model")) else 0.0
    smape = row.get("xgb_smape", np.nan)
    if pd.isna(smape):
        smape_penalty = 0.05
    else:
        smape_penalty = float(np.clip((float(smape) - 85.0) / 150.0, 0.0, 0.20))
    revenue_score = min(math.log1p(float(row.get("total_revenue", 0.0))) / 14.0, 1.0) * 0.05
    confidence = 0.70 + history_score + route_score + revenue_score - smape_penalty
    return float(np.clip(confidence, 0.55, 0.94))


def _scenario_metrics_for_row(row: pd.Series, delta_pct: float) -> dict[str, float]:
    current_price = float(row["current_price"])
    baseline_demand = max(float(row["baseline_demand_30"]), 0.0)
    elasticity = float(row["elasticity"])
    new_price = max(current_price * (1.0 + delta_pct), 0.01)
    demand_multiplier = np.clip(1.0 + elasticity * delta_pct, 0.25, 1.75)
    adjusted_demand = baseline_demand * float(demand_multiplier)
    baseline_revenue = current_price * baseline_demand
    adjusted_revenue = new_price * adjusted_demand
    baseline_margin = max(current_price - float(row["unit_cost"]), 0.0) * baseline_demand
    adjusted_margin = max(new_price - float(row["unit_cost"]), 0.0) * adjusted_demand
    return {
        "suggested_price": new_price,
        "predicted_demand_30": adjusted_demand,
        "baseline_demand_30": baseline_demand,
        "expected_revenue_30": adjusted_revenue,
        "baseline_revenue_30": baseline_revenue,
        "expected_margin_30": adjusted_margin,
        "baseline_margin_30": baseline_margin,
        "revenue_lift_30": adjusted_revenue - baseline_revenue,
        "margin_lift_30": adjusted_margin - baseline_margin,
        "demand_change_pct": (adjusted_demand - baseline_demand) / baseline_demand if baseline_demand else 0.0,
        "price_change_pct": delta_pct,
    }


def _best_price_delta(row: pd.Series) -> float:
    candidates = np.linspace(-0.12, 0.12, 25)
    best_delta = 0.0
    best_score = -np.inf
    for delta in candidates:
        metrics = _scenario_metrics_for_row(row, float(delta))
        new_margin_rate = (metrics["suggested_price"] - float(row["unit_cost"])) / metrics["suggested_price"]
        if new_margin_rate < float(row["min_margin_rate"]):
            continue
        score = metrics["expected_revenue_30"] + metrics["expected_margin_30"] * 0.35
        if float(row.get("recent_revenue_30", 0.0)) <= 0:
            score *= 0.90
        if abs(delta) > 0.08:
            score *= 0.98
        if score > best_score:
            best_score = score
            best_delta = float(delta)
    return best_delta


def _risk_level(price_change_pct: float, demand_change_pct: float, confidence: float, revenue_lift: float) -> str:
    if confidence < 0.70 or price_change_pct <= -0.08 or demand_change_pct <= -0.12:
        return "High"
    if abs(price_change_pct) > 0.055 or confidence < 0.80 or revenue_lift > 10000:
        return "Medium"
    return "Low"


def scenario_risk_level(row: pd.Series, metrics: dict[str, float]) -> str:
    return _risk_level(
        float(metrics["price_change_pct"]),
        float(metrics["demand_change_pct"]),
        float(row["confidence"]),
        float(metrics["revenue_lift_30"]),
    )


def _recommendation_reason(row: pd.Series, metrics: dict[str, float]) -> str:
    delta = metrics["price_change_pct"]
    if delta > 0.01 and row["demand_growth_30"] >= 0:
        return "Recent demand is holding up and modelled elasticity leaves room to improve margin."
    if delta > 0.01:
        return "Current price is below the modeled revenue sweet spot while margin remains healthy."
    if delta < -0.01:
        return "A controlled markdown is expected to recover volume without breaching the margin guardrail."
    return "Current price is close to the modeled optimum; monitor before changing."


def build_opportunities(catalog: pd.DataFrame) -> pd.DataFrame:
    eligible = catalog[catalog["is_sellable"] & catalog["is_recently_active"] & catalog["current_price"].gt(0)].copy()
    rows: list[dict[str, object]] = []
    for _, row in eligible.iterrows():
        suggested_delta = _best_price_delta(row)
        metrics = _scenario_metrics_for_row(row, suggested_delta)
        if metrics["revenue_lift_30"] <= 0 and abs(suggested_delta) < 0.02:
            continue
        risk = _risk_level(
            metrics["price_change_pct"],
            metrics["demand_change_pct"],
            float(row["confidence"]),
            metrics["revenue_lift_30"],
        )
        priority_score = metrics["revenue_lift_30"] * float(row["confidence"])
        rows.append(
            {
                "StockCode": row["StockCode"],
                "product_name": row["product_name"],
                "category": row["category"],
                "current_price": float(row["current_price"]),
                "suggested_price": metrics["suggested_price"],
                "price_change_pct": metrics["price_change_pct"],
                "demand_change_pct": metrics["demand_change_pct"],
                "predicted_demand_30": metrics["predicted_demand_30"],
                "expected_revenue_30": metrics["expected_revenue_30"],
                "revenue_lift_30": metrics["revenue_lift_30"],
                "margin_lift_30": metrics["margin_lift_30"],
                "risk_level": risk,
                "confidence": float(row["confidence"]),
                "reason": _recommendation_reason(row, metrics),
                "priority_score": priority_score,
                "action": "Apply" if risk == "Low" else "Review",
            }
        )

    opportunities = pd.DataFrame(rows)
    if opportunities.empty:
        return opportunities
    return opportunities.sort_values(["priority_score", "confidence"], ascending=False).reset_index(drop=True)


def build_category_summary(catalog: pd.DataFrame) -> pd.DataFrame:
    sellable = catalog[catalog["is_sellable"]].copy()
    grouped = (
        sellable.groupby("category", as_index=False)
        .agg(
            products=("StockCode", "nunique"),
            revenue=("recent_revenue_30", "sum"),
            previous_revenue=("previous_revenue_30", "sum"),
            demand=("recent_demand_30", "sum"),
            avg_margin=("margin_rate", "mean"),
            elasticity=("elasticity", "mean"),
            model_ready=("is_model_ready", "sum"),
        )
    )
    grouped["revenue_growth"] = safe_pct_change(grouped["revenue"], grouped["previous_revenue"])
    return grouped.sort_values("revenue", ascending=False).reset_index(drop=True)


def build_overview_metrics(
    daily_totals: pd.DataFrame,
    catalog: pd.DataFrame,
    opportunities: pd.DataFrame,
) -> dict[str, float | int | pd.Timestamp]:
    latest_date = daily_totals["invoice_date"].max()
    recent_start = latest_date - pd.Timedelta(days=29)
    previous_start = latest_date - pd.Timedelta(days=59)
    previous_end = latest_date - pd.Timedelta(days=30)

    recent = daily_totals[daily_totals["invoice_date"].between(recent_start, latest_date)]
    previous = daily_totals[daily_totals["invoice_date"].between(previous_start, previous_end)]
    recent_revenue = float(recent["revenue"].sum())
    previous_revenue = float(previous["revenue"].sum())
    recent_demand = float(recent["quantity_sold"].sum())
    previous_demand = float(previous["quantity_sold"].sum())
    sellable = catalog[catalog["is_sellable"]]

    return {
        "latest_date": latest_date,
        "revenue_30": recent_revenue,
        "revenue_growth": (recent_revenue - previous_revenue) / previous_revenue if previous_revenue else 0.0,
        "demand_30": recent_demand,
        "demand_growth": (recent_demand - previous_demand) / previous_demand if previous_demand else 0.0,
        "avg_margin": float(np.average(sellable["margin_rate"], weights=np.maximum(sellable["recent_revenue_30"], 1.0))),
        "active_opportunities": int(len(opportunities)),
        "high_impact_opportunities": int((opportunities["revenue_lift_30"] >= opportunities["revenue_lift_30"].quantile(0.80)).sum())
        if not opportunities.empty
        else 0,
        "products_tracked": int(sellable["StockCode"].nunique()),
        "model_ready_products": int(sellable["is_model_ready"].sum()),
        "estimated_revenue_lift": float(opportunities["revenue_lift_30"].clip(lower=0).sum()) if not opportunities.empty else 0.0,
    }


def aggregate_revenue_forecast(daily_totals: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    history = daily_totals.tail(120).copy()
    history = history.rename(columns={"invoice_date": "date"})
    history["kind"] = "Actual"
    history["forecast_revenue"] = np.nan

    recent = history.tail(60).copy()
    weekday_means = recent.groupby(recent["date"].dt.dayofweek)["revenue"].mean()
    last_date = daily_totals["invoice_date"].max()
    recent_total = history.tail(30)["revenue"].sum()
    previous_total = history.iloc[-60:-30]["revenue"].sum()
    growth = np.clip((recent_total - previous_total) / previous_total if previous_total else 0.0, -0.12, 0.12)

    future_rows = []
    for step, future_date in enumerate(pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D"), start=1):
        base = float(weekday_means.get(future_date.dayofweek, recent["revenue"].mean()))
        ramp = 1.0 + growth * (step / horizon)
        future_rows.append(
            {
                "date": future_date,
                "quantity_sold": np.nan,
                "revenue": np.nan,
                "forecast_revenue": base * ramp,
                "kind": "Forecast",
            }
        )

    return pd.concat([history, pd.DataFrame(future_rows)], ignore_index=True, sort=False)


def price_curve_for_product(row: pd.Series, steps: int = 41) -> pd.DataFrame:
    current_price = float(row["current_price"])
    price_values = np.linspace(current_price * 0.75, current_price * 1.25, steps)
    rows = []
    for price in price_values:
        delta = (price / current_price) - 1.0
        metrics = _scenario_metrics_for_row(row, float(delta))
        rows.append(
            {
                "price": price,
                "price_change_pct": delta,
                "expected_revenue_30": metrics["expected_revenue_30"],
                "expected_margin_30": metrics["expected_margin_30"],
                "predicted_demand_30": metrics["predicted_demand_30"],
            }
        )
    return pd.DataFrame(rows)


def scenario_forecast(
    product_daily: pd.DataFrame,
    row: pd.Series,
    price_adjustment_pct: float,
    horizon: int = 30,
    forecast_scenarios: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    product_history = product_daily[product_daily["StockCode"].eq(str(row["StockCode"]))].sort_values("date").copy()
    last_date = product_history["date"].max()
    recent = product_history.tail(120).copy()
    weekday_means = recent.groupby(recent["date"].dt.dayofweek)["quantity_sold"].mean()
    baseline_mean = max(float(recent["quantity_sold"].tail(30).mean()), float(row["mean_daily_demand"]), 0.01)

    metrics = _scenario_metrics_for_row(row, price_adjustment_pct / 100.0)
    demand_multiplier = metrics["predicted_demand_30"] / metrics["baseline_demand_30"] if metrics["baseline_demand_30"] else 1.0
    current_price = float(row["current_price"])
    scenario_price = float(metrics["suggested_price"])
    unit_cost = float(row["unit_cost"])

    history_rows = recent[["date", "quantity_sold"]].rename(columns={"quantity_sold": "actual_demand"})
    forecast_columns = [
        "baseline_forecast",
        "scenario_forecast",
        "lower_bound",
        "upper_bound",
        "expected_forecast",
        "high_demand_forecast",
        "simulated_volatile_demand",
        "residual_sim_q10",
        "residual_sim_q50",
        "residual_sim_q90",
        "expected_revenue",
        "high_demand_revenue",
        "simulated_volatile_revenue",
        "residual_q10_revenue",
        "residual_q90_revenue",
        "baseline_expected_revenue",
    ]
    for col in forecast_columns:
        history_rows[col] = np.nan
    history_rows["kind"] = "Actual"

    product_forecasts = pd.DataFrame()
    if forecast_scenarios is not None and not forecast_scenarios.empty:
        product_forecasts = (
            forecast_scenarios[forecast_scenarios["StockCode"].eq(str(row["StockCode"]))]
            .sort_values("forecast_date")
            .head(horizon)
            .copy()
        )
        if len(product_forecasts) < horizon:
            product_forecasts = pd.DataFrame()

    if not product_forecasts.empty:
        demand_cols = [
            "expected_forecast",
            "high_demand_forecast",
            "simulated_volatile_demand",
            "residual_sim_q10",
            "residual_sim_q50",
            "residual_sim_q90",
        ]
        for col in demand_cols:
            product_forecasts[col] = pd.to_numeric(product_forecasts[col], errors="coerce").fillna(0.0).clip(lower=0.0)

        base_expected_total = float(product_forecasts["expected_forecast"].sum())
        forecast_rows = pd.DataFrame(
            {
                "date": product_forecasts["forecast_date"],
                "actual_demand": np.nan,
                "expected_forecast": product_forecasts["expected_forecast"] * demand_multiplier,
                "high_demand_forecast": product_forecasts["high_demand_forecast"] * demand_multiplier,
                "simulated_volatile_demand": product_forecasts["simulated_volatile_demand"] * demand_multiplier,
                "residual_sim_q10": product_forecasts["residual_sim_q10"] * demand_multiplier,
                "residual_sim_q50": product_forecasts["residual_sim_q50"] * demand_multiplier,
                "residual_sim_q90": product_forecasts["residual_sim_q90"] * demand_multiplier,
                "kind": "Forecast",
            }
        )
        forecast_rows["baseline_forecast"] = product_forecasts["expected_forecast"]
        forecast_rows["scenario_forecast"] = forecast_rows["expected_forecast"]
        forecast_rows["lower_bound"] = forecast_rows["residual_sim_q10"]
        forecast_rows["upper_bound"] = forecast_rows["residual_sim_q90"]
        forecast_rows["expected_revenue"] = forecast_rows["expected_forecast"] * scenario_price
        forecast_rows["high_demand_revenue"] = forecast_rows["high_demand_forecast"] * scenario_price
        forecast_rows["simulated_volatile_revenue"] = forecast_rows["simulated_volatile_demand"] * scenario_price
        forecast_rows["residual_q10_revenue"] = forecast_rows["residual_sim_q10"] * scenario_price
        forecast_rows["residual_q90_revenue"] = forecast_rows["residual_sim_q90"] * scenario_price
        forecast_rows["baseline_expected_revenue"] = product_forecasts["expected_forecast"] * current_price

        expected_total = float(forecast_rows["expected_forecast"].sum())
        high_total = float(forecast_rows["high_demand_forecast"].sum())
        volatile_total = float(forecast_rows["simulated_volatile_demand"].sum())
        q10_total = float(forecast_rows["residual_sim_q10"].sum())
        q90_total = float(forecast_rows["residual_sim_q90"].sum())
        baseline_revenue = current_price * base_expected_total
        expected_revenue = float(forecast_rows["expected_revenue"].sum())
        baseline_margin = max(current_price - unit_cost, 0.0) * base_expected_total
        expected_margin = max(scenario_price - unit_cost, 0.0) * expected_total

        residual_source = str(product_forecasts["residual_source"].dropna().iloc[0]) if product_forecasts["residual_source"].notna().any() else "unknown"
        residual_count = int(float(product_forecasts["residual_count"].max())) if "residual_count" in product_forecasts else 0
        metrics.update(
            {
                "baseline_demand_30": base_expected_total,
                "predicted_demand_30": expected_total,
                "expected_demand_30": expected_total,
                "high_demand_30": high_total,
                "simulated_volatile_demand_30": volatile_total,
                "residual_q10_demand_30": q10_total,
                "residual_q50_demand_30": float(forecast_rows["residual_sim_q50"].sum()),
                "residual_q90_demand_30": q90_total,
                "baseline_revenue_30": baseline_revenue,
                "expected_revenue_30": expected_revenue,
                "high_demand_revenue_30": float(forecast_rows["high_demand_revenue"].sum()),
                "simulated_volatile_revenue_30": float(forecast_rows["simulated_volatile_revenue"].sum()),
                "residual_q10_revenue_30": float(forecast_rows["residual_q10_revenue"].sum()),
                "residual_q90_revenue_30": float(forecast_rows["residual_q90_revenue"].sum()),
                "baseline_margin_30": baseline_margin,
                "expected_margin_30": expected_margin,
                "revenue_lift_30": expected_revenue - baseline_revenue,
                "margin_lift_30": expected_margin - baseline_margin,
                "demand_change_pct": (expected_total - base_expected_total) / base_expected_total if base_expected_total else 0.0,
                "forecast_data_source": "model_artifact",
                "residual_source": residual_source,
                "residual_count": residual_count,
                "expected_peak_daily_demand": float(forecast_rows["expected_forecast"].max()),
                "high_demand_peak_daily_demand": float(forecast_rows["high_demand_forecast"].max()),
                "simulated_volatile_peak_daily_demand": float(forecast_rows["simulated_volatile_demand"].max()),
                "residual_q90_peak_daily_demand": float(forecast_rows["residual_sim_q90"].max()),
                "high_demand_gap_pct": (high_total - expected_total) / expected_total if expected_total else 0.0,
                "volatile_gap_pct": (volatile_total - expected_total) / expected_total if expected_total else 0.0,
                "uncertainty_range_width_pct": (q90_total - q10_total) / expected_total if expected_total else 0.0,
            }
        )

        forecast = pd.concat([history_rows, forecast_rows], ignore_index=True, sort=False)
        return forecast, metrics

    confidence_width = 0.16 + (1.0 - float(row["confidence"])) * 0.20

    future_rows = []
    for step, future_date in enumerate(pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D"), start=1):
        base = float(weekday_means.get(future_date.dayofweek, baseline_mean))
        if base <= 0:
            base = baseline_mean
        baseline = base * (1.0 + 0.03 * math.sin(step / 4.0))
        forecast = baseline * demand_multiplier
        q10 = forecast * (1.0 - confidence_width)
        q90 = forecast * (1.0 + confidence_width)
        high = q90
        volatile = max(forecast * (1.0 + 0.18 * math.sin(step * 1.7)), 0.0)
        future_rows.append(
            {
                "date": future_date,
                "actual_demand": np.nan,
                "baseline_forecast": baseline,
                "scenario_forecast": forecast,
                "lower_bound": q10,
                "upper_bound": q90,
                "expected_forecast": forecast,
                "high_demand_forecast": high,
                "simulated_volatile_demand": volatile,
                "residual_sim_q10": q10,
                "residual_sim_q50": forecast,
                "residual_sim_q90": q90,
                "expected_revenue": forecast * scenario_price,
                "high_demand_revenue": high * scenario_price,
                "simulated_volatile_revenue": volatile * scenario_price,
                "residual_q10_revenue": q10 * scenario_price,
                "residual_q90_revenue": q90 * scenario_price,
                "baseline_expected_revenue": baseline * current_price,
                "kind": "Forecast",
            }
        )

    forecast_rows = pd.DataFrame(future_rows)
    base_expected_total = float(forecast_rows["baseline_forecast"].sum())
    expected_total = float(forecast_rows["expected_forecast"].sum())
    high_total = float(forecast_rows["high_demand_forecast"].sum())
    volatile_total = float(forecast_rows["simulated_volatile_demand"].sum())
    q10_total = float(forecast_rows["residual_sim_q10"].sum())
    q90_total = float(forecast_rows["residual_sim_q90"].sum())
    baseline_revenue = current_price * base_expected_total
    expected_revenue = float(forecast_rows["expected_revenue"].sum())
    baseline_margin = max(current_price - unit_cost, 0.0) * base_expected_total
    expected_margin = max(scenario_price - unit_cost, 0.0) * expected_total
    metrics.update(
        {
            "baseline_demand_30": base_expected_total,
            "predicted_demand_30": expected_total,
            "expected_demand_30": expected_total,
            "high_demand_30": high_total,
            "simulated_volatile_demand_30": volatile_total,
            "residual_q10_demand_30": q10_total,
            "residual_q50_demand_30": expected_total,
            "residual_q90_demand_30": q90_total,
            "baseline_revenue_30": baseline_revenue,
            "expected_revenue_30": expected_revenue,
            "high_demand_revenue_30": float(forecast_rows["high_demand_revenue"].sum()),
            "simulated_volatile_revenue_30": float(forecast_rows["simulated_volatile_revenue"].sum()),
            "residual_q10_revenue_30": float(forecast_rows["residual_q10_revenue"].sum()),
            "residual_q90_revenue_30": float(forecast_rows["residual_q90_revenue"].sum()),
            "baseline_margin_30": baseline_margin,
            "expected_margin_30": expected_margin,
            "revenue_lift_30": expected_revenue - baseline_revenue,
            "margin_lift_30": expected_margin - baseline_margin,
            "demand_change_pct": (expected_total - base_expected_total) / base_expected_total if base_expected_total else 0.0,
            "forecast_data_source": "synthetic_fallback",
            "residual_source": "synthetic_confidence_band",
            "residual_count": 0,
            "expected_peak_daily_demand": float(forecast_rows["expected_forecast"].max()),
            "high_demand_peak_daily_demand": float(forecast_rows["high_demand_forecast"].max()),
            "simulated_volatile_peak_daily_demand": float(forecast_rows["simulated_volatile_demand"].max()),
            "residual_q90_peak_daily_demand": float(forecast_rows["residual_sim_q90"].max()),
            "high_demand_gap_pct": (high_total - expected_total) / expected_total if expected_total else 0.0,
            "volatile_gap_pct": (volatile_total - expected_total) / expected_total if expected_total else 0.0,
            "uncertainty_range_width_pct": (q90_total - q10_total) / expected_total if expected_total else 0.0,
        }
    )
    forecast = pd.concat([history_rows, forecast_rows], ignore_index=True, sort=False)
    return forecast, metrics


def build_dashboard_context(root: Path) -> dict[str, object]:
    product_daily = load_product_daily(root)
    daily_totals = load_daily_totals(root)
    route_metrics = load_route_metrics(root)
    feature_groups = load_feature_group_importance(root)
    three_forecasts = load_three_forecasts(root)
    catalog = build_catalog(product_daily, route_metrics)
    opportunities = build_opportunities(catalog)
    category_summary = build_category_summary(catalog)
    overview_metrics = build_overview_metrics(daily_totals, catalog, opportunities)
    revenue_forecast = aggregate_revenue_forecast(daily_totals)

    return {
        "product_daily": product_daily,
        "daily_totals": daily_totals,
        "route_metrics": route_metrics,
        "feature_groups": feature_groups,
        "three_forecasts": three_forecasts,
        "catalog": catalog,
        "opportunities": opportunities,
        "category_summary": category_summary,
        "overview_metrics": overview_metrics,
        "revenue_forecast": revenue_forecast,
    }
