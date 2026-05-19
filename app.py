from __future__ import annotations

from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NAV_PAGES = ["Overview", "Product Pricing", "Scenario Analysis", "AI Recommendations"]


def load_dependencies():
    try:
        import plotly.graph_objects as go
        import streamlit as st

        from src.dashboard_data import (
            build_dashboard_context,
            price_curve_for_product,
            scenario_risk_level,
            scenario_forecast,
        )
        from src.dashboard_assistant import RECOMMENDED_DASHBOARD_PROMPTS, answer_dashboard_question
        from src.decision_store import read_decisions, record_decision
        from src.gemini_agent import generate_recommendation
    except ImportError as exc:
        print(f"Missing dashboard dependency: {exc.name}")
        print("Install requirements before running: streamlit run app.py")
        return None

    return {
        "go": go,
        "st": st,
        "answer_dashboard_question": answer_dashboard_question,
        "build_dashboard_context": build_dashboard_context,
        "generate_recommendation": generate_recommendation,
        "price_curve_for_product": price_curve_for_product,
        "read_decisions": read_decisions,
        "recommended_dashboard_prompts": RECOMMENDED_DASHBOARD_PROMPTS,
        "record_decision": record_decision,
        "scenario_risk_level": scenario_risk_level,
        "scenario_forecast": scenario_forecast,
    }


def money(value: float, decimals: int = 1) -> str:
    value = float(value or 0.0)
    sign = "-" if value < 0 else ""
    absolute = abs(value)
    if absolute >= 1_000_000:
        return f"{sign}${absolute / 1_000_000:.2f}M"
    if absolute >= 1_000:
        return f"{sign}${absolute / 1_000:.{decimals}f}K"
    return f"{sign}${absolute:,.0f}"


def pct(value: float, decimals: int = 1, signed: bool = True) -> str:
    value = float(value or 0.0) * 100.0
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:.{decimals}f}%"


def signed_money(value: float) -> str:
    return f"+{money(value)}" if value >= 0 else money(value)


def format_decision_time(timestamp: object) -> str:
    text = str(timestamp or "")
    if not text:
        return "Unknown time"
    return text.replace("T", " ").replace("Z", "")[:16]


def apply_theme(st) -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #081431;
            --muted: #62708f;
            --line: #dce5f5;
            --blue: #0f67ff;
            --green: #07976d;
            --orange: #f47b20;
            --red: #e34242;
            --soft-blue: #eef5ff;
            --soft-green: #eaf8f1;
            --soft-orange: #fff2e8;
        }
        div[data-testid="stToolbar"],
        div[data-testid="stToolbarActions"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"],
        #MainMenu,
        footer {
            visibility: hidden;
            height: 0;
            min-height: 0;
            display: none;
        }
        header[data-testid="stHeader"],
        div[data-testid="stHeader"],
        div[data-testid="stAppHeader"],
        .stAppHeader {
            background: transparent !important;
            box-shadow: none !important;
            border: none !important;
            height: 3rem !important;
            min-height: 3rem !important;
            display: block !important;
            visibility: visible !important;
        }
        header[data-testid="stHeader"] *,
        div[data-testid="stHeader"] *,
        div[data-testid="stAppHeader"] *,
        .stAppHeader * {
            color: #0f67ff !important;
            fill: #0f67ff !important;
        }
        div[data-testid="collapsedControl"],
        button[data-testid="collapsedControl"],
        div[data-testid="stSidebarCollapsedControl"],
        button[data-testid="stSidebarCollapsedControl"] {
            visibility: visible !important;
            display: flex !important;
            position: fixed !important;
            top: 0.65rem !important;
            left: 0.65rem !important;
            z-index: 999999 !important;
            background: #ffffff !important;
            border: 1px solid #c9d8ef !important;
            border-radius: 8px !important;
            box-shadow: 0 4px 14px rgba(35, 50, 88, 0.12) !important;
            opacity: 1 !important;
            pointer-events: auto !important;
        }
        div[data-testid="collapsedControl"] button,
        div[data-testid="collapsedControl"] svg,
        button[data-testid="collapsedControl"] svg,
        div[data-testid="stSidebarCollapsedControl"] button,
        div[data-testid="stSidebarCollapsedControl"] svg,
        button[data-testid="stSidebarCollapsedControl"] svg {
            color: #0f67ff !important;
            fill: #0f67ff !important;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(15, 103, 255, 0.045), transparent 32rem),
                linear-gradient(180deg, #f8fbff 0%, #f3f7fc 100%);
            color: var(--ink);
        }
        .block-container {
            max-width: 1480px;
            padding-top: 1rem;
            padding-bottom: 2rem;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fbfdff 0%, #edf4fc 100%);
            border-right: 1px solid var(--line);
        }
        section[data-testid="stSidebar"] * {
            color: #344461;
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {
            color: var(--muted);
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            color: #283853 !important;
            background: transparent;
            border-radius: 8px;
            padding: 0.2rem 0.35rem;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label p,
        section[data-testid="stSidebar"] [role="radiogroup"] label span {
            color: #344461 !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(15, 103, 255, 0.07);
        }
        h1, h2, h3 {
            color: var(--ink);
            letter-spacing: 0;
        }
        h1 {
            font-size: 2.05rem;
            line-height: 1.1;
            margin-bottom: 0.2rem;
        }
        h2 {
            font-size: 1.15rem;
        }
        .app-title-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.35rem;
        }
        .app-subtitle {
            color: var(--muted);
            font-size: 0.98rem;
            margin-bottom: 1rem;
        }
        .model-pill {
            color: var(--blue);
            background: #eef5ff;
            border: 1px solid #c7dbff;
            border-radius: 8px;
            padding: 0.45rem 0.75rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .metric-card, .panel, .category-card, .assistant-panel {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid var(--line);
            border-radius: 8px;
            box-shadow: 0 8px 22px rgba(35, 50, 88, 0.045);
        }
        .metric-card {
            padding: 1rem 1.1rem;
            min-height: 120px;
        }
        .metric-label {
            color: var(--ink);
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }
        .metric-value {
            color: var(--blue);
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.1;
        }
        .metric-subtext {
            color: var(--muted);
            font-size: 0.8rem;
            margin-top: 0.55rem;
        }
        .delta-positive { color: var(--green); font-weight: 700; }
        .delta-negative { color: var(--red); font-weight: 700; }
        .tone-green .metric-value { color: var(--green); }
        .tone-orange .metric-value { color: var(--orange); }
        .tone-purple .metric-value { color: #6044d8; }
        .panel {
            padding: 1rem;
            margin-top: 0.85rem;
        }
        .category-card {
            padding: 0.85rem 0.95rem;
            min-height: 108px;
        }
        .category-name {
            font-weight: 800;
            color: var(--ink);
            font-size: 0.95rem;
        }
        .category-value {
            font-size: 1.25rem;
            font-weight: 800;
            margin-top: 0.2rem;
        }
        .section-kicker {
            color: var(--muted);
            font-size: 0.82rem;
            margin-top: -0.25rem;
        }
        .assistant-panel {
            background: linear-gradient(135deg, #f4fffa 0%, #f6fbff 100%);
            border-color: #bfe8da;
            padding: 1.1rem;
            min-height: 100%;
        }
        .insight-title {
            font-weight: 800;
            color: var(--ink);
            margin-bottom: 0.2rem;
        }
        .insight-copy {
            color: #263654;
            font-size: 0.9rem;
            margin-bottom: 0.8rem;
        }
        .risk-pill {
            border-radius: 8px;
            padding: 0.2rem 0.55rem;
            font-size: 0.78rem;
            font-weight: 800;
            display: inline-block;
        }
        .risk-low { background: var(--soft-green); color: var(--green); }
        .risk-medium { background: var(--soft-orange); color: #bd5b00; }
        .risk-high { background: #ffeaea; color: var(--red); }
        .row-card {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
            margin-bottom: 0.55rem;
        }
        .product-title {
            font-weight: 800;
            color: var(--ink);
            font-size: 0.94rem;
        }
        .product-meta {
            color: var(--muted);
            font-size: 0.78rem;
        }
        .price-up { color: var(--green); font-weight: 800; }
        .price-down { color: var(--red); font-weight: 800; }
        .sidebar-brand {
            font-size: 1.2rem;
            font-weight: 900;
            color: var(--ink);
            margin-bottom: 0.1rem;
        }
        .sidebar-subtitle {
            color: var(--muted);
            font-size: 0.82rem;
            margin-bottom: 1rem;
        }
        .sidebar-status {
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.85rem;
            margin-top: 1rem;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
        }
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p,
        label,
        .stSelectbox label,
        .stTextInput label,
        .stSlider label {
            color: #344461 !important;
            font-weight: 700;
        }
        .stTextInput input,
        .stSelectbox [data-baseweb="select"] > div,
        .stNumberInput input,
        textarea {
            color: var(--ink) !important;
            background: #ffffff !important;
            border-color: #c9d8ef !important;
            box-shadow: none !important;
        }
        .stTextInput input::placeholder {
            color: #8491a9 !important;
            opacity: 1 !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="menu"] {
            color: var(--ink) !important;
            background: #ffffff !important;
        }
        [data-baseweb="option"] {
            color: var(--ink) !important;
        }
        .stSlider [data-baseweb="slider"] div {
            color: #344461 !important;
        }
        .stButton > button,
        div[data-testid="stButton"] > button,
        button[data-testid="baseButton-secondary"],
        button[data-testid="baseButton-primary"] {
            border-radius: 8px;
            font-weight: 800;
            color: #0f4fd3 !important;
            background: #f7fbff !important;
            border: 1px solid #bcd2f5 !important;
            box-shadow: 0 2px 6px rgba(15, 103, 255, 0.08) !important;
            min-height: 2.35rem;
        }
        .stButton > button *,
        div[data-testid="stButton"] > button *,
        button[data-testid="baseButton-secondary"] *,
        button[data-testid="baseButton-primary"] * {
            color: inherit !important;
        }
        .stButton > button:hover,
        div[data-testid="stButton"] > button:hover,
        button[data-testid="baseButton-secondary"]:hover {
            color: #ffffff !important;
            background: #0f67ff !important;
            border-color: #0f67ff !important;
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="baseButton-primary"],
        div[data-testid="stButton"] > button[kind="primary"],
        button[data-testid="baseButton-primary"] {
            color: #ffffff !important;
            background: #0f67ff !important;
            border-color: #0f67ff !important;
        }
        .stButton > button:disabled {
            color: #8a96aa !important;
            background: #eef3f9 !important;
            border-color: #d8e2f1 !important;
        }
        .status-pill {
            border-radius: 8px;
            padding: 0.18rem 0.5rem;
            font-size: 0.74rem;
            font-weight: 800;
            display: inline-block;
            background: var(--soft-blue);
            color: var(--blue);
        }
        .decision-item {
            border-bottom: 1px solid var(--line);
            padding: 0.6rem 0;
        }
        .decision-item:last-child {
            border-bottom: none;
        }
        .policy-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.75rem;
            margin-top: 0.65rem;
            background: rgba(255, 255, 255, 0.72);
        }
        .guardrail-pass { color: var(--green); font-weight: 800; }
        .guardrail-warning { color: #bd5b00; font-weight: 800; }
        .guardrail-fail { color: var(--red); font-weight: 800; }
        .top-nav-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid var(--line);
            border-radius: 8px;
            box-shadow: 0 8px 22px rgba(35, 50, 88, 0.045);
        }
        .logo-mark {
            width: 2.15rem;
            height: 2.15rem;
            border-radius: 8px;
            display: grid;
            place-items: center;
            color: #ffffff;
            background: linear-gradient(135deg, #0f67ff 0%, #07976d 100%);
            font-weight: 900;
            letter-spacing: 0;
        }
        .top-nav-title {
            color: var(--ink);
            font-size: 1rem;
            font-weight: 900;
            line-height: 1.05;
        }
        .top-nav-subtitle {
            color: var(--muted);
            font-size: 0.78rem;
            margin-top: 0.1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def title_bar(st, title: str, subtitle: str, pill: str = "Model Artifacts Ready") -> None:
    st.markdown(
        f"""
        <div class="app-title-row">
            <div>
                <h1>{escape(title)}</h1>
                <div class="app-subtitle">{escape(subtitle)}</div>
            </div>
            <div class="model-pill">{escape(pill)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(st, label: str, value: str, delta: str = "", subtext: str = "", tone: str = "blue") -> None:
    delta_class = "delta-positive"
    if delta.strip().startswith("-"):
        delta_class = "delta-negative"
    st.markdown(
        f"""
        <div class="metric-card tone-{escape(tone)}">
            <div class="metric-label">{escape(label)}</div>
            <div class="metric-value">{escape(value)}</div>
            <div class="metric-subtext">
                <span>{escape(subtext)}</span>
                <span class="{delta_class}">{escape(delta)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge(risk: str) -> str:
    risk_key = str(risk).lower()
    return f'<span class="risk-pill risk-{escape(risk_key)}">{escape(str(risk))}</span>'


def section_label(st, title: str, subtitle: str | None = None) -> None:
    st.markdown(f"### {title}")
    if subtitle:
        st.markdown(f'<div class="section-kicker">{escape(subtitle)}</div>', unsafe_allow_html=True)


def row_value(row: object, key: str, default: object = None) -> object:
    if row is None:
        return default
    try:
        value = row.get(key, default)
    except AttributeError:
        try:
            value = row[key]
        except (KeyError, TypeError, IndexError):
            value = default
    try:
        if value != value:
            return default
    except Exception:
        pass
    return value


def as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def scenario_margin_rate(suggested_price: float, unit_cost: float) -> float:
    if suggested_price <= 0:
        return 0.0
    return (suggested_price - unit_cost) / suggested_price


def recommendation_session_key(payload: dict[str, object]) -> str:
    stock_code = "".join(char if char.isalnum() else "_" for char in str(payload.get("StockCode", "sku")))
    suggested_price = as_float(payload.get("suggested_price"))
    price_change = as_float(payload.get("price_change_pct"))
    horizon = int(as_float(payload.get("horizon_days"), 30))
    return f"ai-{payload.get('context_type', 'pricing')}-{stock_code}-{suggested_price:.4f}-{price_change:.4f}-{horizon}"


def build_opportunity_payload(row: object, catalog_row: object) -> dict[str, object]:
    current_price = as_float(row_value(row, "current_price"))
    suggested_price = as_float(row_value(row, "suggested_price"))
    demand_change = as_float(row_value(row, "demand_change_pct"))
    predicted_demand = as_float(row_value(row, "predicted_demand_30"))
    denominator = 1.0 + demand_change
    baseline_demand = predicted_demand / denominator if denominator > 0.01 else as_float(row_value(catalog_row, "baseline_demand_30"))
    revenue_lift = as_float(row_value(row, "revenue_lift_30"))
    expected_revenue = as_float(row_value(row, "expected_revenue_30"))
    baseline_revenue = expected_revenue - revenue_lift if expected_revenue else current_price * baseline_demand
    unit_cost = as_float(row_value(catalog_row, "unit_cost"))
    margin_lift = as_float(row_value(row, "margin_lift_30"))
    baseline_margin = max(current_price - unit_cost, 0.0) * baseline_demand
    expected_margin = baseline_margin + margin_lift

    return {
        "context_type": "product_pricing_opportunity",
        "StockCode": str(row_value(row, "StockCode", row_value(catalog_row, "StockCode", ""))),
        "product_name": str(row_value(row, "product_name", row_value(catalog_row, "product_name", "Unknown product"))),
        "category": str(row_value(row, "category", row_value(catalog_row, "category", "Uncategorized"))),
        "current_price": current_price,
        "suggested_price": suggested_price,
        "price_change_pct": as_float(row_value(row, "price_change_pct")),
        "baseline_demand_30": baseline_demand,
        "predicted_demand_30": predicted_demand,
        "demand_change_pct": demand_change,
        "baseline_revenue_30": baseline_revenue,
        "expected_revenue_30": expected_revenue,
        "revenue_lift_30": revenue_lift,
        "baseline_margin_30": baseline_margin,
        "expected_margin_30": expected_margin,
        "margin_lift_30": margin_lift,
        "risk_level": str(row_value(row, "risk_level", "Medium")),
        "confidence": as_float(row_value(row, "confidence", row_value(catalog_row, "confidence"))),
        "elasticity": as_float(row_value(catalog_row, "elasticity")),
        "current_margin_rate": as_float(row_value(catalog_row, "margin_rate")),
        "min_margin_rate": as_float(row_value(catalog_row, "min_margin_rate")),
        "scenario_margin_rate": scenario_margin_rate(suggested_price, unit_cost),
        "unit_cost": unit_cost,
        "existing_reason": str(row_value(row, "reason", "")),
        "derived_demo_estimates": True,
    }


def build_scenario_payload(
    product_row: object,
    scenario_metrics: dict[str, object],
    horizon: int,
    risk_level: str,
    scenario_frame: object | None = None,
) -> dict[str, object]:
    current_price = as_float(row_value(product_row, "current_price"))
    suggested_price = as_float(scenario_metrics.get("suggested_price"))
    unit_cost = as_float(row_value(product_row, "unit_cost"))

    def rounded(value: object) -> float:
        return round(as_float(value), 3)

    forecast_daily_records: list[dict[str, object]] = []
    if scenario_frame is not None:
        try:
            forecast_rows = scenario_frame[scenario_frame["kind"].eq("Forecast")]
            for _, forecast_row in forecast_rows.iterrows():
                date_value = row_value(forecast_row, "date", "")
                if hasattr(date_value, "date"):
                    date_text = str(date_value.date())
                else:
                    date_text = str(date_value)
                forecast_daily_records.append(
                    {
                        "date": date_text,
                        "expected_demand": rounded(row_value(forecast_row, "expected_forecast")),
                        "high_demand": rounded(row_value(forecast_row, "high_demand_forecast")),
                        "simulated_volatile_demand": rounded(row_value(forecast_row, "simulated_volatile_demand")),
                        "typical_q10_demand": rounded(row_value(forecast_row, "residual_sim_q10")),
                        "typical_q90_demand": rounded(row_value(forecast_row, "residual_sim_q90")),
                        "expected_revenue": rounded(row_value(forecast_row, "expected_revenue")),
                        "high_demand_revenue": rounded(row_value(forecast_row, "high_demand_revenue")),
                        "simulated_volatile_revenue": rounded(row_value(forecast_row, "simulated_volatile_revenue")),
                        "typical_q10_revenue": rounded(row_value(forecast_row, "residual_q10_revenue")),
                        "typical_q90_revenue": rounded(row_value(forecast_row, "residual_q90_revenue")),
                    }
                )
        except Exception:
            forecast_daily_records = []

    return {
        "context_type": "scenario_analysis",
        "StockCode": str(row_value(product_row, "StockCode", "")),
        "product_name": str(row_value(product_row, "product_name", "Unknown product")),
        "category": str(row_value(product_row, "category", "Uncategorized")),
        "horizon_days": int(horizon),
        "current_price": current_price,
        "suggested_price": suggested_price,
        "price_change_pct": as_float(scenario_metrics.get("price_change_pct")),
        "baseline_demand_30": as_float(scenario_metrics.get("baseline_demand_30")),
        "predicted_demand_30": as_float(scenario_metrics.get("predicted_demand_30")),
        "demand_change_pct": as_float(scenario_metrics.get("demand_change_pct")),
        "baseline_revenue_30": as_float(scenario_metrics.get("baseline_revenue_30")),
        "expected_revenue_30": as_float(scenario_metrics.get("expected_revenue_30")),
        "revenue_lift_30": as_float(scenario_metrics.get("revenue_lift_30")),
        "baseline_margin_30": as_float(scenario_metrics.get("baseline_margin_30")),
        "expected_margin_30": as_float(scenario_metrics.get("expected_margin_30")),
        "margin_lift_30": as_float(scenario_metrics.get("margin_lift_30")),
        "risk_level": risk_level,
        "confidence": as_float(row_value(product_row, "confidence")),
        "elasticity": as_float(row_value(product_row, "elasticity")),
        "current_margin_rate": as_float(row_value(product_row, "margin_rate")),
        "min_margin_rate": as_float(row_value(product_row, "min_margin_rate")),
        "scenario_margin_rate": scenario_margin_rate(suggested_price, unit_cost),
        "unit_cost": unit_cost,
        "derived_demo_estimates": True,
        "forecast_data_source": str(scenario_metrics.get("forecast_data_source", "synthetic_fallback")),
        "residual_source": str(scenario_metrics.get("residual_source", "")),
        "residual_count": int(as_float(scenario_metrics.get("residual_count"))),
        "forecast_scenarios": {
            "expected_forecast": {
                "demand_30": rounded(scenario_metrics.get("expected_demand_30", scenario_metrics.get("predicted_demand_30"))),
                "revenue_30": rounded(scenario_metrics.get("expected_revenue_30")),
                "peak_daily_demand": rounded(scenario_metrics.get("expected_peak_daily_demand")),
            },
            "high_demand_forecast": {
                "demand_30": rounded(scenario_metrics.get("high_demand_30")),
                "revenue_30": rounded(scenario_metrics.get("high_demand_revenue_30")),
                "peak_daily_demand": rounded(scenario_metrics.get("high_demand_peak_daily_demand")),
                "gap_vs_expected_pct": rounded(scenario_metrics.get("high_demand_gap_pct")),
            },
            "simulated_volatile_demand": {
                "demand_30": rounded(scenario_metrics.get("simulated_volatile_demand_30")),
                "revenue_30": rounded(scenario_metrics.get("simulated_volatile_revenue_30")),
                "peak_daily_demand": rounded(scenario_metrics.get("simulated_volatile_peak_daily_demand")),
                "gap_vs_expected_pct": rounded(scenario_metrics.get("volatile_gap_pct")),
            },
            "typical_volatile_uncertainty_range": {
                "q10_demand_30": rounded(scenario_metrics.get("residual_q10_demand_30")),
                "q90_demand_30": rounded(scenario_metrics.get("residual_q90_demand_30")),
                "q10_revenue_30": rounded(scenario_metrics.get("residual_q10_revenue_30")),
                "q90_revenue_30": rounded(scenario_metrics.get("residual_q90_revenue_30")),
                "q90_peak_daily_demand": rounded(scenario_metrics.get("residual_q90_peak_daily_demand")),
                "range_width_vs_expected_pct": rounded(scenario_metrics.get("uncertainty_range_width_pct")),
            },
        },
        "forecast_daily": forecast_daily_records,
    }


def render_ai_recommendation(st, result: dict[str, object]) -> None:
    recommendation = result.get("recommendation", result)
    if not isinstance(recommendation, dict):
        st.warning("Recommendation output could not be displayed.")
        return

    if result.get("fallback_used"):
        st.caption(f"Fallback reasoning used: {result.get('fallback_reason', 'Gemini was unavailable.')}")

    st.markdown(f"**Recommended action:** `{str(recommendation.get('recommended_action', 'review')).upper()}`")
    st.write(str(recommendation.get("summary", "")))
    st.caption(str(recommendation.get("confidence_explanation", "")))

    st.markdown("**Reasoning**")
    for item in recommendation.get("reasoning", []):
        st.markdown(f"- {item}")

    st.markdown("**Key risks**")
    for item in recommendation.get("key_risks", []):
        st.markdown(f"- {item}")

    st.markdown("**Guardrail checks**")
    for check in recommendation.get("guardrail_checks", []):
        name = str(check.get("name", "Guardrail"))
        status = str(check.get("status", "warning")).upper()
        detail = str(check.get("detail", ""))
        st.markdown(f"- **{name}** `{status}`: {detail}")

    st.info(str(recommendation.get("manager_note", "")))


def render_dashboard_assistant(st, context: dict[str, object], answer_dashboard_question, recommended_prompts: list[str]) -> None:
    if "dashboard_assistant_question" not in st.session_state:
        st.session_state["dashboard_assistant_question"] = ""

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_label(st, "Ask the Dashboard", "Gemini answers from the loaded catalog, categories, revenue trend, glossary, and opportunity queue")

    selected_prompt = None
    prompt_rows = [recommended_prompts[:3], recommended_prompts[3:6]]
    for prompt_row in prompt_rows:
        prompt_cols = st.columns(3)
        for col, prompt in zip(prompt_cols, prompt_row):
            if col.button(prompt, key=f"dashboard-assistant-prompt-{prompt}", use_container_width=True):
                selected_prompt = prompt

    if selected_prompt:
        st.session_state["dashboard_assistant_question"] = selected_prompt
        with st.spinner("Asking the dashboard assistant..."):
            st.session_state["dashboard_assistant_result"] = answer_dashboard_question(selected_prompt, context, ROOT)

    question = st.text_input(
        "Ask a question",
        key="dashboard_assistant_question",
        placeholder="Try: Find doormat products, summarize Bath & Beauty, or explain price elasticity...",
    )
    ask_cols = st.columns([0.85, 3.15])
    if ask_cols[0].button("Ask Assistant", type="primary", use_container_width=True):
        with st.spinner("Asking the dashboard assistant..."):
            st.session_state["dashboard_assistant_result"] = answer_dashboard_question(question, context, ROOT)
    ask_cols[1].caption("The assistant uses compact dashboard data slices and will say when it is relying on derived demo estimates.")

    result = st.session_state.get("dashboard_assistant_result")
    if isinstance(result, dict):
        assistant = result.get("assistant", {})
        if not isinstance(assistant, dict):
            assistant = {}
        if result.get("fallback_used"):
            st.caption(f"Fallback reasoning used: {result.get('fallback_reason', 'Gemini was unavailable.')}")
        else:
            st.caption(f"Gemini response from {result.get('model', 'configured model')} | intent: {result.get('intent', 'general')}")

        answer = str(assistant.get("answer", "")).strip()
        if answer:
            st.markdown(answer)
        if assistant.get("summary"):
            st.info(str(assistant["summary"]))

        detail_cols = st.columns([1.0, 1.0])
        with detail_cols[0]:
            st.markdown("**Referenced data**")
            for item in assistant.get("referenced_data", []):
                st.markdown(f"- {item}")
        with detail_cols[1]:
            st.markdown("**Suggested follow-ups**")
            for item in assistant.get("suggested_followups", []):
                st.markdown(f"- {item}")
        if assistant.get("limitations"):
            st.caption(str(assistant["limitations"]))
    else:
        st.caption("Use a recommended prompt or ask your own question about products, categories, metrics, revenue trend, or how to use the app.")

    st.markdown("</div>", unsafe_allow_html=True)


def record_manager_action(st, record_decision, payload: dict[str, object], action: str, note: str) -> None:
    try:
        record_decision(ROOT, payload, action, note)
        st.success(f"Recorded manager action: {action}.")
    except Exception as exc:
        st.error(f"Could not record manager action: {exc}")


def render_decision_controls(st, record_decision, payload: dict[str, object], key_prefix: str) -> None:
    st.markdown("**Record manager decision**")
    decision_cols = st.columns(4)
    for col, label, action in zip(
        decision_cols,
        ["Approve", "Reject", "Schedule", "Apply"],
        ["approve", "reject", "schedule", "apply"],
    ):
        if col.button(label, key=f"{key_prefix}-{action}", use_container_width=True):
            record_manager_action(st, record_decision, payload, action, f"{label} recorded from Scenario Analysis.")


def latest_decision_by_stock(decisions: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    latest: dict[str, dict[str, object]] = {}
    for record in decisions:
        stock_code = str(record.get("StockCode", ""))
        if not stock_code:
            continue
        latest[stock_code] = record
    return latest


def render_recent_decisions(st, decisions: list[dict[str, object]], limit: int = 5) -> None:
    if not decisions:
        st.caption("No manager decisions have been recorded yet.")
        return

    for record in reversed(decisions[-limit:]):
        action = str(record.get("user_action", "decision")).upper()
        product_name = str(record.get("product_name", "Unknown product"))
        stock_code = str(record.get("StockCode", ""))
        timestamp = format_decision_time(record.get("timestamp"))
        note = str(record.get("note", ""))
        st.markdown(
            f"""
            <div class="decision-item">
                <div><span class="status-pill">{escape(action)}</span> <strong>{escape(product_name)}</strong></div>
                <div class="product-meta">SKU: {escape(stock_code)} | {escape(timestamp)}</div>
                <div class="product-meta">{escape(note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def style_chart(fig):
    fig.update_layout(
        font={"family": "Arial, sans-serif", "color": "#263654", "size": 12},
        legend={
            "font": {"color": "#344461", "size": 11},
            "bgcolor": "rgba(255,255,255,0.78)",
            "bordercolor": "rgba(220,229,245,0.9)",
            "borderwidth": 1,
        },
        hoverlabel={
            "bgcolor": "#ffffff",
            "bordercolor": "#c9d8ef",
            "font": {"color": "#081431"},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.35)",
    )
    fig.update_xaxes(
        tickfont={"color": "#62708f"},
        title_font={"color": "#344461"},
        gridcolor="#e7edf8",
        linecolor="#c9d8ef",
        zerolinecolor="#c9d8ef",
    )
    fig.update_yaxes(
        tickfont={"color": "#62708f"},
        title_font={"color": "#344461"},
        gridcolor="#e7edf8",
        linecolor="#c9d8ef",
        zerolinecolor="#c9d8ef",
    )
    return fig


def set_active_page(st, page: str) -> None:
    st.session_state["active_page"] = page
    st.session_state["sidebar_page"] = page


def persistent_top_nav(st) -> str:
    if st.session_state.get("active_page") not in NAV_PAGES:
        st.session_state["active_page"] = NAV_PAGES[0]

    st.markdown(
        """
        <div class="top-nav-brand">
            <div class="logo-mark">PO</div>
            <div>
                <div class="top-nav-title">PriceOptima</div>
                <div class="top-nav-subtitle">Navigation stays available even if the native Streamlit sidebar is collapsed.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_cols = st.columns([1, 1, 1, 1, 2.4])
    for col, page_name in zip(nav_cols[:4], NAV_PAGES):
        if col.button(
            page_name,
            key=f"top-nav-{page_name}",
            type="primary" if st.session_state["active_page"] == page_name else "secondary",
            use_container_width=True,
        ):
            set_active_page(st, page_name)
            st.rerun()
    return st.session_state["active_page"]


def sidebar(st, context: dict[str, object]) -> tuple[str, int, str]:
    metrics = context["overview_metrics"]
    categories = ["All Categories"] + context["category_summary"]["category"].tolist()

    st.sidebar.markdown('<div class="sidebar-brand">PriceOptima</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="sidebar-subtitle">Retail Intelligence</div>', unsafe_allow_html=True)
    active_page = st.session_state.get("active_page", NAV_PAGES[0])
    page_index = NAV_PAGES.index(active_page) if active_page in NAV_PAGES else 0
    page = st.sidebar.radio(
        "Navigation",
        NAV_PAGES,
        index=page_index,
        key="sidebar_page",
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = page

    st.sidebar.markdown("---")
    price_adjustment = st.sidebar.slider("Simulated Price Adjustment (%)", -20, 20, 8, 1)
    selected_category = st.sidebar.selectbox("Product Category", categories)
    st.sidebar.button("Run Scenario", type="primary", use_container_width=True)

    latest_date = metrics["latest_date"].strftime("%b %d, %Y")
    st.sidebar.markdown(
        f"""
        <div class="sidebar-status">
            <strong>Model Artifacts Loaded</strong><br>
            Routed forecast outputs<br>
            <span style="color:#07976d;font-weight:700;">{metrics["model_ready_products"]:,} model-ready products</span>
        </div>
        <div class="sidebar-status">
            <strong>Data Last Updated</strong><br>
            {escape(latest_date)}
        </div>
        """,
        unsafe_allow_html=True,
    )
    return page, price_adjustment, selected_category


def revenue_chart(go, revenue_forecast):
    fig = go.Figure()
    actual = revenue_forecast[revenue_forecast["kind"].eq("Actual")]
    forecast = revenue_forecast[revenue_forecast["kind"].eq("Forecast")]
    fig.add_trace(
        go.Scatter(
            x=actual["date"],
            y=actual["revenue"],
            mode="lines",
            name="Revenue Actual",
            line={"color": "#0f67ff", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["forecast_revenue"],
            mode="lines",
            name="Revenue Forecast",
            line={"color": "#0f67ff", "width": 3, "dash": "dash"},
        )
    )
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "y": 1.08},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_tickprefix="$",
        xaxis_title=None,
        yaxis_title=None,
    )
    fig.update_yaxes(gridcolor="#e7edf8")
    fig.update_xaxes(gridcolor="#eef3fb")
    return style_chart(fig)


def elasticity_chart(go, category_summary):
    data = category_summary.sort_values("elasticity").head(9)
    colors = ["#0f67ff" if value <= -1.0 else "#07976d" for value in data["elasticity"]]
    fig = go.Figure(
        go.Bar(
            x=data["elasticity"],
            y=data["category"],
            orientation="h",
            marker_color=colors,
            text=[f"{value:.2f}" for value in data["elasticity"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 30, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Price elasticity",
        yaxis_title=None,
    )
    fig.update_xaxes(gridcolor="#e7edf8", zeroline=True, zerolinecolor="#aebbd4")
    return style_chart(fig)


def demand_chart(go, scenario_frame):
    actual = scenario_frame[scenario_frame["kind"].eq("Actual")]
    forecast = scenario_frame[scenario_frame["kind"].eq("Forecast")]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual["date"],
            y=actual["actual_demand"],
            name="Historical Demand",
            mode="lines",
            line={"color": "#0f67ff", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["residual_sim_q90"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["residual_sim_q10"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(15,103,255,0.12)",
            name="Typical Volatile Range",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["expected_forecast"],
            name="Expected Forecast",
            mode="lines",
            line={"color": "#f47b20", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["high_demand_forecast"],
            name="High-Demand Forecast",
            mode="lines",
            line={"color": "#07976d", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["simulated_volatile_demand"],
            name="Simulated Volatile Demand",
            mode="lines",
            line={"color": "#e34242", "width": 2.5, "dash": "dash"},
        )
    )
    fig.update_layout(
        height=360,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "y": 1.08},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title=None,
        yaxis_title="Demand units",
    )
    fig.update_yaxes(gridcolor="#e7edf8")
    fig.update_xaxes(gridcolor="#eef3fb")
    return style_chart(fig)


def price_curve_chart(go, curve, current_price: float, scenario_price: float, scenario_metrics: dict[str, object] | None = None):
    best = curve.sort_values("expected_revenue_30", ascending=False).iloc[0]
    y_values = curve["expected_revenue_30"].dropna().astype(float).tolist()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve["price"],
            y=curve["expected_revenue_30"],
            mode="lines",
            name="Expected Revenue",
            line={"color": "#0f67ff", "width": 3.2, "shape": "spline", "smoothing": 0.55},
            hovertemplate="Price: $%{x:.2f}<br>Revenue: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[float(best["price"])],
            y=[float(best["expected_revenue_30"])],
            mode="markers",
            name="Sweet Spot",
            marker={"size": 12, "color": "#07976d", "line": {"color": "#ffffff", "width": 2}},
            hovertemplate="Sweet spot<br>Price: $%{x:.2f}<br>Revenue: $%{y:,.0f}<extra></extra>",
        )
    )
    scenario_y = curve.iloc[(curve["price"] - scenario_price).abs().argsort()[:1]]["expected_revenue_30"].iloc[0]
    if scenario_metrics is not None:
        scenario_y = as_float(scenario_metrics.get("expected_revenue_30"), float(scenario_y))
    current_y = curve.iloc[(curve["price"] - current_price).abs().argsort()[:1]]["expected_revenue_30"].iloc[0]
    y_values.extend([float(current_y), float(scenario_y), float(best["expected_revenue_30"])])
    fig.add_vline(x=current_price, line_dash="dot", line_color="rgba(244,123,32,0.70)", line_width=2)
    fig.add_vline(x=scenario_price, line_dash="dash", line_color="rgba(7,151,109,0.70)", line_width=2)
    fig.add_trace(
        go.Scatter(
            x=[current_price, scenario_price],
            y=[current_y, scenario_y],
            mode="markers",
            name="Current and Scenario",
            marker={"size": 9, "color": ["#f47b20", "#07976d"], "line": {"color": "#ffffff", "width": 1.5}},
            hovertemplate="Price: $%{x:.2f}<br>Revenue: $%{y:,.0f}<extra></extra>",
        )
    )
    if scenario_metrics is not None:
        q10_revenue = as_float(scenario_metrics.get("residual_q10_revenue_30"))
        q90_revenue = as_float(scenario_metrics.get("residual_q90_revenue_30"))
        high_revenue = as_float(scenario_metrics.get("high_demand_revenue_30"))
        volatile_revenue = as_float(scenario_metrics.get("simulated_volatile_revenue_30"))
        y_values.extend([value for value in [q10_revenue, q90_revenue, high_revenue, volatile_revenue] if value > 0])
        if q90_revenue > 0 or q10_revenue > 0:
            fig.add_trace(
                go.Scatter(
                    x=[scenario_price, scenario_price],
                    y=[q10_revenue, q90_revenue],
                    mode="lines",
                    name="Volatile Revenue Range",
                    line={"color": "rgba(15,103,255,0.22)", "width": 12},
                    hovertemplate="Typical volatile range<br>$%{y:,.0f}<extra></extra>",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[scenario_price, scenario_price, scenario_price],
                y=[scenario_y, high_revenue, volatile_revenue],
                mode="markers",
                name="Scenario Revenues",
                marker={
                    "size": [10, 11, 10],
                    "color": ["#f47b20", "#07976d", "#d84a4a"],
                    "symbol": ["circle", "diamond", "x"],
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                text=["Expected", "High-demand", "Volatile path"],
                hovertemplate="%{text}<br>Price: $%{x:.2f}<br>Revenue: $%{y:,.0f}<extra></extra>",
            )
        )

    x_min = float(curve["price"].min())
    x_max = float(curve["price"].max())
    x_pad = max((x_max - x_min) * 0.08, current_price * 0.035)
    y_min = min(y_values) if y_values else 0.0
    y_max = max(y_values) if y_values else 1.0
    y_pad = max((y_max - y_min) * 0.22, y_max * 0.08, 1.0)
    y_floor = max(0.0, y_min - y_pad)
    y_ceiling = y_max + y_pad

    fig.add_annotation(
        x=float(best["price"]),
        y=float(best["expected_revenue_30"]),
        text=f"Optimal ${float(best['price']):.2f}",
        showarrow=False,
        yshift=18,
        font={"color": "#07976d", "size": 11},
        bgcolor="rgba(255,255,255,0.72)",
        bordercolor="rgba(7,151,109,0.20)",
        borderpad=3,
    )
    fig.update_layout(
        height=390,
        margin={"l": 14, "r": 18, "t": 72, "b": 18},
        legend={"orientation": "h", "y": 1.22, "x": 0, "yanchor": "bottom", "xanchor": "left"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Price",
        yaxis_title="Expected revenue, 30 days",
        yaxis_tickprefix="$",
        xaxis_tickprefix="$",
    )
    fig.update_yaxes(gridcolor="#dfe8f6", range=[y_floor, y_ceiling], nticks=6)
    fig.update_xaxes(gridcolor="#eef3fb", range=[x_min - x_pad, x_max + x_pad], nticks=6)
    return style_chart(fig)


def opportunities_table(opportunities, limit: int = 8):
    table = opportunities.head(limit).copy()
    table["Product"] = table["product_name"] + " (" + table["StockCode"] + ")"
    table["Current Price"] = table["current_price"].map(lambda value: f"${value:.2f}")
    table["Suggested Price"] = table["suggested_price"].map(lambda value: f"${value:.2f}")
    table["Price Change"] = table["price_change_pct"].map(lambda value: pct(value))
    table["Demand Impact"] = table["demand_change_pct"].map(lambda value: pct(value))
    table["Revenue Lift"] = table["revenue_lift_30"].map(signed_money)
    table["Confidence"] = table["confidence"].map(lambda value: f"{value * 100:.0f}%")
    return table[
        [
            "Product",
            "category",
            "Current Price",
            "Suggested Price",
            "Price Change",
            "Demand Impact",
            "Revenue Lift",
            "risk_level",
            "Confidence",
        ]
    ].rename(columns={"category": "Category", "risk_level": "Risk"})


def render_overview(st, go, context: dict[str, object], answer_dashboard_question, recommended_prompts: list[str]) -> None:
    title_bar(
        st,
        "Retail Pricing Command Center",
        "Executive overview of pricing performance, opportunities, and recommendation signals across the catalog.",
        "Multi-Product Mode",
    )
    metrics = context["overview_metrics"]
    opportunities = context["opportunities"]
    category_summary = context["category_summary"]

    cols = st.columns(4)
    with cols[0]:
        metric_card(st, "Total Revenue", money(metrics["revenue_30"], 2), pct(metrics["revenue_growth"]), "vs. prior 30 days ")
    with cols[1]:
        metric_card(st, "Total Forecasted Demand", f"{metrics['demand_30'] / 1000:.1f}K units", pct(metrics["demand_growth"]), "vs. prior 30 days ", "green")
    with cols[2]:
        metric_card(st, "Avg. Margin", pct(metrics["avg_margin"], signed=False), "+derived", "demo margin model ", "purple")
    with cols[3]:
        metric_card(st, "Active Price Opportunities", f"{metrics['active_opportunities']:,}", f"{metrics['high_impact_opportunities']} high impact", "", "green")

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_label(st, "Category Performance", "Recent 30-day performance by derived category")
    category_cols = st.columns(min(5, len(category_summary)))
    for col, (_, row) in zip(category_cols, category_summary.head(5).iterrows()):
        delta_class = "delta-positive" if row["revenue_growth"] >= 0 else "delta-negative"
        with col:
            st.markdown(
                f"""
                <div class="category-card">
                    <div class="category-name">{escape(row["category"])}</div>
                    <div class="category-value">{money(row["revenue"])}</div>
                    <div class="{delta_class}">{pct(row["revenue_growth"])}</div>
                    <div class="product-meta">{int(row["products"]):,} products</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    chart_col, elastic_col, insight_col = st.columns([1.45, 1.0, 1.05])
    with chart_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_label(st, "Daily Revenue Trend")
        st.plotly_chart(
            revenue_chart(go, context["revenue_forecast"]),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with elastic_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_label(st, "Price Elasticity by Category")
        st.plotly_chart(
            elasticity_chart(go, category_summary),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with insight_col:
        top_categories = category_summary.head(3)["category"].tolist()
        uplift = metrics["estimated_revenue_lift"]
        high_count = metrics["high_impact_opportunities"]
        st.markdown(
            f"""
            <div class="assistant-panel">
                <h3>Strategy Assistant</h3>
                <div class="insight-title">Focus areas</div>
                <div class="insight-copy">{escape(", ".join(top_categories))} are carrying the largest recent revenue pools.</div>
                <div class="insight-title">{high_count} high-impact opportunities</div>
                <div class="insight-copy">Estimated 30-day uplift across active recommendations is <strong>{money(uplift, 2)}</strong>.</div>
                <div class="insight-title">Guardrail</div>
                <div class="insight-copy">Low-risk moves stay near the modeled price sweet spot and preserve derived margin thresholds.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_dashboard_assistant(st, context, answer_dashboard_question, recommended_prompts)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_label(st, "Top Price Opportunities Requiring Attention")
    st.dataframe(opportunities_table(opportunities, 6), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_pricing(st, context: dict[str, object], selected_category: str, generate_recommendation, record_decision) -> None:
    title_bar(
        st,
        "Product Pricing Opportunities",
        "Pricing recommendations across the active product portfolio.",
        "Model Artifacts Ready",
    )
    opportunities = context["opportunities"].copy()
    catalog_index = context["catalog"].set_index("StockCode", drop=False)
    metrics = context["overview_metrics"]

    cols = st.columns(4)
    with cols[0]:
        metric_card(st, "Products Tracked", f"{metrics['products_tracked']:,}", "", "sellable SKUs")
    with cols[1]:
        metric_card(st, "Opportunities Identified", f"{len(opportunities):,}", "", "active recommendations", "green")
    with cols[2]:
        metric_card(st, "Estimated Revenue Lift", money(metrics["estimated_revenue_lift"], 2), "", "next 30 days", "purple")
    with cols[3]:
        review_count = int(opportunities["risk_level"].isin(["Medium", "High"]).sum())
        metric_card(st, "Items Requiring Review", f"{review_count:,}", "", "manager approval", "orange")

    filter_cols = st.columns([1.5, 1.0, 1.0, 1.0, 0.9])
    with filter_cols[0]:
        search = st.text_input("Search products", placeholder="Search by name or StockCode...")
    with filter_cols[1]:
        categories = ["All Categories"] + sorted(opportunities["category"].dropna().unique().tolist())
        category_index = categories.index(selected_category) if selected_category in categories else 0
        category = st.selectbox("Category", categories, index=category_index)
    with filter_cols[2]:
        risk = st.selectbox("Risk Level", ["All", "Low", "Medium", "High"])
    with filter_cols[3]:
        sort_mode = st.selectbox("Sort", ["Impact High", "Confidence High", "Price Change"])
    with filter_cols[4]:
        rows = st.selectbox("Rows", [8, 12, 20], index=0)

    filtered = opportunities.copy()
    if category != "All Categories":
        filtered = filtered[filtered["category"].eq(category)]
    if risk != "All":
        filtered = filtered[filtered["risk_level"].eq(risk)]
    if search:
        search_lower = search.lower()
        filtered = filtered[
            filtered["product_name"].str.lower().str.contains(search_lower)
            | filtered["StockCode"].str.lower().str.contains(search_lower)
        ]
    if sort_mode == "Confidence High":
        filtered = filtered.sort_values(["confidence", "revenue_lift_30"], ascending=False)
    elif sort_mode == "Price Change":
        filtered = filtered.assign(abs_change=filtered["price_change_pct"].abs()).sort_values("abs_change", ascending=False)
    else:
        filtered = filtered.sort_values("revenue_lift_30", ascending=False)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_label(st, "Opportunity Queue", f"Showing {min(len(filtered), rows)} of {len(filtered):,} matching opportunities")
    header = st.columns([2.5, 0.9, 1.0, 1.0, 1.1, 0.8, 0.85, 0.95])
    for col, label in zip(
        header,
        ["Product", "Current", "Suggested", "Demand", "Revenue Lift", "Risk", "AI", "Action"],
    ):
        col.markdown(f"**{label}**")

    for _, row in filtered.head(rows).iterrows():
        stock_code = str(row["StockCode"])
        catalog_row = catalog_index.loc[stock_code] if stock_code in catalog_index.index else row
        payload = build_opportunity_payload(row, catalog_row)
        ai_key = recommendation_session_key(payload)

        st.markdown('<div class="row-card">', unsafe_allow_html=True)
        cols = st.columns([2.5, 0.9, 1.0, 1.0, 1.1, 0.8, 0.85, 0.95])
        cols[0].markdown(
            f"""
            <div class="product-title">{escape(row["product_name"])}</div>
            <div class="product-meta">SKU: {escape(row["StockCode"])} | {escape(row["category"])}</div>
            """,
            unsafe_allow_html=True,
        )
        cols[1].markdown(f"${row['current_price']:.2f}")
        price_class = "price-up" if row["suggested_price"] >= row["current_price"] else "price-down"
        cols[2].markdown(
            f'<span class="{price_class}">${row["suggested_price"]:.2f}</span><br><span class="product-meta">{pct(row["price_change_pct"])}</span>',
            unsafe_allow_html=True,
        )
        demand_class = "delta-positive" if row["demand_change_pct"] >= 0 else "delta-negative"
        cols[3].markdown(f'<span class="{demand_class}">{pct(row["demand_change_pct"])}</span>', unsafe_allow_html=True)
        cols[4].markdown(f'<span class="delta-positive">{signed_money(row["revenue_lift_30"])}</span>', unsafe_allow_html=True)
        cols[5].markdown(risk_badge(row["risk_level"]), unsafe_allow_html=True)
        if cols[6].button("Explain", key=f"explain-{ai_key}", use_container_width=True):
            with st.spinner("Generating AI recommendation..."):
                st.session_state[ai_key] = generate_recommendation(payload, ROOT)
        button_type = "primary" if row["action"] == "Apply" else "secondary"
        if cols[7].button(row["action"], key=f"action-{ai_key}", type=button_type, use_container_width=True):
            action = "apply" if row["action"] == "Apply" else "schedule"
            note = f"{row['action']} selected from Product Pricing opportunity queue."
            record_manager_action(st, record_decision, payload, action, note)
        if ai_key in st.session_state:
            render_ai_recommendation(st, st.session_state[ai_key])
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_scenario(
    st,
    go,
    context: dict[str, object],
    scenario_forecast,
    price_curve_for_product,
    sidebar_delta: int,
    selected_category: str,
    generate_recommendation,
    record_decision,
    scenario_risk_level,
) -> None:
    title_bar(
        st,
        "Product Scenario Analysis",
        "Analyze a product-level price move before it becomes a recommendation.",
        "Scenario Mode",
    )
    catalog = context["catalog"]
    product_daily = context["product_daily"]
    forecast_scenarios = context.get("three_forecasts")
    products = catalog[catalog["is_sellable"] & catalog["is_recently_active"]].copy()
    categories = sorted(products["category"].dropna().unique().tolist())
    default_category = selected_category if selected_category in categories else categories[0]

    control_cols = st.columns([1.2, 1.8, 0.9, 1.5])
    with control_cols[0]:
        category = st.selectbox("Category", categories, index=categories.index(default_category))
    category_products = products[products["category"].eq(category)].sort_values("recent_revenue_30", ascending=False)
    options = {
        f"{name} ({code})": code
        for name, code in zip(category_products["product_name"], category_products["StockCode"])
    }
    with control_cols[1]:
        selected_label = st.selectbox("Product", list(options.keys()))
    with control_cols[2]:
        horizon = st.selectbox("Forecast Horizon", [14, 30, 60], index=1)
    with control_cols[3]:
        price_adjustment = st.slider("Price Adjustment (%)", -20, 20, int(sidebar_delta), 1)

    selected_code = options[selected_label]
    product_row = products[products["StockCode"].eq(selected_code)].iloc[0]
    scenario_frame, scenario_metrics = scenario_forecast(product_daily, product_row, price_adjustment, horizon, forecast_scenarios)
    scenario_risk = scenario_risk_level(product_row, scenario_metrics)
    scenario_payload_data = build_scenario_payload(product_row, scenario_metrics, horizon, scenario_risk, scenario_frame)
    scenario_ai_key = recommendation_session_key(scenario_payload_data)
    curve = price_curve_for_product(product_row)
    scenario_price = scenario_metrics["suggested_price"]

    metric_cols = st.columns(5)
    with metric_cols[0]:
        metric_card(st, "Current Price", f"${product_row['current_price']:.2f}", "", product_row["StockCode"])
    with metric_cols[1]:
        metric_card(st, "Proposed Price", f"${scenario_price:.2f}", pct(price_adjustment / 100.0), "vs. current", "green")
    with metric_cols[2]:
        metric_card(st, "Predicted Demand", f"{scenario_metrics['predicted_demand_30']:,.0f} units", pct(scenario_metrics["demand_change_pct"]), "vs. baseline", "purple")
    with metric_cols[3]:
        revenue_delta = scenario_metrics["revenue_lift_30"] / scenario_metrics["baseline_revenue_30"] if scenario_metrics["baseline_revenue_30"] else 0
        metric_card(st, "Expected Revenue", money(scenario_metrics["expected_revenue_30"], 2), pct(revenue_delta), "vs. baseline", "green")
    with metric_cols[4]:
        margin_delta = scenario_metrics["margin_lift_30"] / scenario_metrics["baseline_margin_30"] if scenario_metrics["baseline_margin_30"] else 0
        metric_card(st, "Margin Change", signed_money(scenario_metrics["margin_lift_30"]), pct(margin_delta), "vs. baseline", "orange")

    chart_cols = st.columns([1.05, 1.0])
    with chart_cols[0]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        source_label = "model-backed scenarios" if scenario_metrics.get("forecast_data_source") == "model_artifact" else "synthetic fallback scenarios"
        section_label(st, "Historical and Forecasted Demand", f"Expected, high-demand, and volatile paths from {source_label}")
        st.plotly_chart(
            demand_chart(go, scenario_frame),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with chart_cols[1]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_label(st, "Price vs Expected Revenue", "Selected-price markers compare expected, high-demand, and volatile revenue")
        st.plotly_chart(
            price_curve_chart(go, curve, float(product_row["current_price"]), float(scenario_price), scenario_metrics),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    direction = "increase" if price_adjustment > 0 else "decrease" if price_adjustment < 0 else "hold"
    confidence = float(product_row["confidence"])
    demand_note = "Demand softness is within the low-risk range." if scenario_metrics["demand_change_pct"] > -0.08 else "Demand drop is material and should be reviewed."
    scenario_margin = as_float(scenario_payload_data["scenario_margin_rate"])
    margin_note = (
        "Derived margin remains above the category guardrail."
        if scenario_margin >= as_float(product_row["min_margin_rate"])
        else "Scenario would fall below the derived margin guardrail."
    )
    high_gap = as_float(scenario_metrics.get("high_demand_gap_pct"))
    uncertainty_width = as_float(scenario_metrics.get("uncertainty_range_width_pct"))
    scenario_note = (
        f"High-demand planning is {high_gap * 100:.0f}% above expected demand, "
        f"and the typical volatile range spans {uncertainty_width * 100:.0f}% of expected demand."
    )
    st.markdown(
        f"""
        <div class="assistant-panel">
            <h3>Recommendation Preview</h3>
            <div class="insight-copy">
                The scenario would <strong>{escape(direction)}</strong> price to <strong>${scenario_price:.2f}</strong>.
                Expected 30-day revenue impact is <strong>{signed_money(scenario_metrics["revenue_lift_30"])}</strong>,
                with confidence at <strong>{confidence * 100:.0f}%</strong> and risk classified as <strong>{escape(scenario_risk)}</strong>.
            </div>
            <div class="insight-title">Reasoning</div>
            <div class="insight-copy">
                Price sensitivity is estimated at {product_row["elasticity"]:.2f}. {escape(demand_note)}
                {escape(margin_note)} {escape(scenario_note)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_label(st, "Gemini Recommendation", "Executive explanation generated from the current scenario payload")
    if st.button("Generate AI Recommendation", key=f"scenario-generate-{scenario_ai_key}", type="primary"):
        with st.spinner("Generating AI recommendation..."):
            st.session_state[scenario_ai_key] = generate_recommendation(scenario_payload_data, ROOT)
    if scenario_ai_key in st.session_state:
        render_ai_recommendation(st, st.session_state[scenario_ai_key])
        render_decision_controls(st, record_decision, scenario_payload_data, scenario_ai_key)
    else:
        st.caption("Generate an AI recommendation to review reasoning, risks, guardrails, and the manager note for this scenario.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_ai_center(
    st,
    context: dict[str, object],
    selected_category: str,
    generate_recommendation,
    record_decision,
    read_decisions,
) -> None:
    title_bar(
        st,
        "AI Recommendations Center",
        "AI-powered pricing suggestions, guardrails, and manager decisions in one review queue.",
        "Gemini Pricing Layer",
    )
    opportunities = context["opportunities"].copy()
    catalog_index = context["catalog"].set_index("StockCode", drop=False)
    metrics = context["overview_metrics"]
    decisions = read_decisions(ROOT)
    decision_lookup = latest_decision_by_stock(decisions)

    low_risk = int(opportunities["risk_level"].eq("Low").sum())
    needs_review = int(opportunities["risk_level"].isin(["Medium", "High"]).sum())
    approved_or_applied = sum(
        1 for record in decisions if str(record.get("user_action", "")).lower() in {"approve", "apply"}
    )

    cols = st.columns(4)
    with cols[0]:
        metric_card(st, "Recommendation Queue", f"{len(opportunities):,}", "", "active opportunities")
    with cols[1]:
        metric_card(st, "Estimated Revenue Gain", money(metrics["estimated_revenue_lift"], 2), "", "next 30 days", "green")
    with cols[2]:
        metric_card(st, "Low-Risk Candidates", f"{low_risk:,}", "", "eligible for fast approval", "purple")
    with cols[3]:
        metric_card(st, "Needs Manager Review", f"{needs_review:,}", f"{approved_or_applied} decided", "medium/high risk", "orange")

    filter_cols = st.columns([1.35, 1.0, 1.0, 0.9])
    with filter_cols[0]:
        search = st.text_input("Search recommendation queue", placeholder="Search by product or SKU...")
    with filter_cols[1]:
        categories = ["All Categories"] + sorted(opportunities["category"].dropna().unique().tolist())
        category_index = categories.index(selected_category) if selected_category in categories else 0
        category = st.selectbox("Category", categories, index=category_index, key="ai-category-filter")
    with filter_cols[2]:
        risk = st.selectbox("Risk", ["All", "Low", "Medium", "High"], key="ai-risk-filter")
    with filter_cols[3]:
        rows = st.selectbox("Rows", [5, 8, 12], index=1, key="ai-row-count")

    filtered = opportunities.copy()
    if category != "All Categories":
        filtered = filtered[filtered["category"].eq(category)]
    if risk != "All":
        filtered = filtered[filtered["risk_level"].eq(risk)]
    if search:
        search_lower = search.lower()
        filtered = filtered[
            filtered["product_name"].str.lower().str.contains(search_lower)
            | filtered["StockCode"].str.lower().str.contains(search_lower)
        ]
    risk_rank = {"High": 0, "Medium": 1, "Low": 2}
    filtered = (
        filtered.assign(risk_rank=filtered["risk_level"].map(risk_rank).fillna(3))
        .sort_values(["risk_rank", "revenue_lift_30"], ascending=[True, False])
        .drop(columns=["risk_rank"])
    )

    queue_col, side_col = st.columns([1.65, 0.85])
    with queue_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_label(st, "Recommendation Queue", f"Showing {min(len(filtered), rows)} of {len(filtered):,} recommendations")

        for _, row in filtered.head(rows).iterrows():
            stock_code = str(row["StockCode"])
            catalog_row = catalog_index.loc[stock_code] if stock_code in catalog_index.index else row
            payload = build_opportunity_payload(row, catalog_row)
            ai_key = f"center-{recommendation_session_key(payload)}"
            latest_decision = decision_lookup.get(stock_code)

            st.markdown('<div class="row-card">', unsafe_allow_html=True)
            top_cols = st.columns([2.3, 0.85, 0.95, 0.9, 0.85])
            top_cols[0].markdown(
                f"""
                <div class="product-title">{escape(row["product_name"])}</div>
                <div class="product-meta">SKU: {escape(stock_code)} | {escape(row["category"])}</div>
                """,
                unsafe_allow_html=True,
            )
            top_cols[1].markdown(f"**${row['suggested_price']:.2f}**<br><span class='product-meta'>{pct(row['price_change_pct'])}</span>", unsafe_allow_html=True)
            top_cols[2].markdown(f"<span class='delta-positive'>{signed_money(row['revenue_lift_30'])}</span><br><span class='product-meta'>revenue lift</span>", unsafe_allow_html=True)
            top_cols[3].markdown(risk_badge(row["risk_level"]), unsafe_allow_html=True)
            top_cols[4].progress(float(row["confidence"]))

            reason = str(row.get("reason", ""))
            if latest_decision:
                decision_text = f"Latest decision: {str(latest_decision.get('user_action', '')).upper()} on {format_decision_time(latest_decision.get('timestamp'))}"
            else:
                decision_text = "No manager decision recorded yet."
            st.caption(f"{reason} {decision_text}")

            action_cols = st.columns([0.95, 0.95, 0.95, 0.95, 1.2])
            if action_cols[0].button("Explain", key=f"ai-center-explain-{ai_key}", use_container_width=True):
                with st.spinner("Generating AI recommendation..."):
                    st.session_state[ai_key] = generate_recommendation(payload, ROOT)
            if action_cols[1].button("Approve", key=f"ai-center-approve-{ai_key}", use_container_width=True):
                record_manager_action(st, record_decision, payload, "approve", "Approve recorded from AI Recommendations Center.")
            if action_cols[2].button("Schedule", key=f"ai-center-schedule-{ai_key}", use_container_width=True):
                record_manager_action(st, record_decision, payload, "schedule", "Schedule recorded from AI Recommendations Center.")
            if action_cols[3].button("Reject", key=f"ai-center-reject-{ai_key}", use_container_width=True):
                record_manager_action(st, record_decision, payload, "reject", "Reject recorded from AI Recommendations Center.")
            if row["risk_level"] == "Low" and action_cols[4].button("Apply Low Risk", key=f"ai-center-apply-{ai_key}", type="primary", use_container_width=True):
                record_manager_action(st, record_decision, payload, "apply", "Low-risk apply recorded from AI Recommendations Center.")

            if ai_key in st.session_state:
                render_ai_recommendation(st, st.session_state[ai_key])
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with side_col:
        st.markdown(
            """
            <div class="assistant-panel">
                <h3>AI Agent is Ready</h3>
                <div class="insight-copy">
                    Gemini explains the selected opportunity from the simulation payload. Pricing math, guardrails,
                    manager decisions, and audit persistence remain owned by the dashboard.
                </div>
                <div class="policy-card">
                    <strong>Low-risk changes</strong><br>
                    <span class="product-meta">Confidence >= 80%, price move near 5%, positive revenue lift.</span>
                </div>
                <div class="policy-card">
                    <strong>Medium/high-risk changes</strong><br>
                    <span class="product-meta">Require manager review before approval or scheduling.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_label(st, "Queue Brief", "Generate an executive note for the highest-impact visible item")
        if not filtered.empty:
            top_row = filtered.iloc[0]
            top_catalog = catalog_index.loc[str(top_row["StockCode"])] if str(top_row["StockCode"]) in catalog_index.index else top_row
            top_payload = build_opportunity_payload(top_row, top_catalog)
            top_key = f"center-brief-{recommendation_session_key(top_payload)}"
            if st.button("Generate Brief", key="generate-ai-center-brief", type="primary", use_container_width=True):
                with st.spinner("Generating queue brief..."):
                    st.session_state[top_key] = generate_recommendation(top_payload, ROOT)
            if top_key in st.session_state:
                render_ai_recommendation(st, st.session_state[top_key])
            else:
                st.caption(f"Top visible item: {top_row['product_name']} ({top_row['StockCode']}).")
        else:
            st.caption("No recommendations match the current filters.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        section_label(st, "Recent Decisions")
        render_recent_decisions(st, decisions)
        st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    deps = load_dependencies()
    if deps is None:
        return

    st = deps["st"]
    go = deps["go"]
    build_dashboard_context = deps["build_dashboard_context"]

    st.set_page_config(page_title="PriceOptima Retail Intelligence", layout="wide", initial_sidebar_state="expanded")

    @st.cache_data(show_spinner="Preparing pricing dashboard data...")
    def get_context():
        return build_dashboard_context(ROOT)

    context = get_context()
    apply_theme(st)
    page = persistent_top_nav(st)
    sidebar_page, sidebar_delta, selected_category = sidebar(st, context)
    page = st.session_state.get("active_page", sidebar_page)

    if page == "Overview":
        render_overview(
            st,
            go,
            context,
            deps["answer_dashboard_question"],
            deps["recommended_dashboard_prompts"],
        )
    elif page == "Product Pricing":
        render_pricing(st, context, selected_category, deps["generate_recommendation"], deps["record_decision"])
    elif page == "Scenario Analysis":
        render_scenario(
            st,
            go,
            context,
            deps["scenario_forecast"],
            deps["price_curve_for_product"],
            sidebar_delta,
            selected_category,
            deps["generate_recommendation"],
            deps["record_decision"],
            deps["scenario_risk_level"],
        )
    else:
        render_ai_center(
            st,
            context,
            selected_category,
            deps["generate_recommendation"],
            deps["record_decision"],
            deps["read_decisions"],
        )


if __name__ == "__main__":
    main()
