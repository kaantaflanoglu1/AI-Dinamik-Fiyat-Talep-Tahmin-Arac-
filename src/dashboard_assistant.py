from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping

from src.gemini_agent import _clear_disabled_local_proxy, load_gemini_settings


RECOMMENDED_DASHBOARD_PROMPTS = [
    "How should I use this dashboard?",
    "Find doormat products and summarize them",
    "Summarize Bath & Beauty",
    "Explain price elasticity",
    "Comment on the daily revenue trend",
    "What needs manager attention today?",
]

ANSWER_SCHEMA = {
    "answer": "string",
    "summary": "string",
    "referenced_data": ["string"],
    "suggested_followups": ["string"],
    "limitations": "string",
}

STOPWORDS = {
    "a",
    "about",
    "all",
    "an",
    "and",
    "app",
    "are",
    "bring",
    "can",
    "category",
    "data",
    "does",
    "for",
    "give",
    "how",
    "i",
    "in",
    "info",
    "information",
    "is",
    "it",
    "look",
    "me",
    "of",
    "on",
    "product",
    "products",
    "show",
    "sold",
    "specific",
    "the",
    "this",
    "to",
    "upon",
    "what",
    "with",
}

TERM_GLOSSARY = {
    "price elasticity": {
        "aliases": ["elasticity", "price sensitivity", "sensitive"],
        "definition": (
            "Price elasticity estimates how demand changes when price changes. In this dashboard values are usually "
            "negative: a more negative value means demand is more sensitive to price increases, while a value closer "
            "to zero means demand is less sensitive."
        ),
    },
    "confidence": {
        "aliases": ["confidence", "confidence score"],
        "definition": (
            "Confidence is a derived demo score based on product history, model readiness, revenue scale, and validation "
            "signals. Lower confidence means recommendations should be reviewed more carefully."
        ),
    },
    "risk level": {
        "aliases": ["risk", "risk level", "high risk", "low risk", "medium risk"],
        "definition": (
            "Risk level is assigned by dashboard guardrails using confidence, price change, demand impact, and revenue "
            "lift. Gemini does not create the risk class; it only explains it."
        ),
    },
    "margin guardrail": {
        "aliases": ["margin", "guardrail", "margin guardrail", "minimum margin"],
        "definition": (
            "The margin guardrail checks whether the suggested price preserves the derived demo margin threshold. "
            "If it fails, the recommendation should be reviewed or rejected."
        ),
    },
    "revenue lift": {
        "aliases": ["revenue lift", "uplift", "gain", "expected revenue"],
        "definition": (
            "Revenue lift is the simulated 30-day revenue difference between the current price baseline and the "
            "scenario or suggested price."
        ),
    },
    "volatile forecast": {
        "aliases": ["q10", "q90", "volatile", "uncertainty", "high-demand", "high demand", "forecast band"],
        "definition": (
            "The scenario charts can show expected demand, a high-demand planning path, a simulated volatile path, "
            "and q10-q90 uncertainty bands. These are planning signals, not guaranteed inventory or demand outcomes."
        ),
    },
}


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt_money(value: Any) -> str:
    value_float = _coerce_float(value)
    sign = "-" if value_float < 0 else ""
    absolute = abs(value_float)
    if absolute >= 1_000_000:
        return f"{sign}${absolute / 1_000_000:.2f}M"
    if absolute >= 1_000:
        return f"{sign}${absolute / 1_000:.1f}K"
    return f"{sign}${absolute:,.0f}"


def _fmt_pct(value: Any) -> str:
    value_float = _coerce_float(value) * 100.0
    prefix = "+" if value_float > 0 else ""
    return f"{prefix}{value_float:.1f}%"


def _normalize(text: Any) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _question_tokens(question: str) -> list[str]:
    tokens: list[str] = []
    for token in _normalize(question).split():
        if len(token) < 3 or token in STOPWORDS:
            continue
        tokens.append(token)
        if token.endswith("s") and len(token) > 4:
            tokens.append(token[:-1])
    unique: list[str] = []
    for token in tokens:
        if token not in unique:
            unique.append(token)
    return unique


def _safe_row_value(row: Any, key: str, default: Any = None) -> Any:
    try:
        value = row.get(key, default)
    except AttributeError:
        try:
            value = row[key]
        except Exception:
            return default
    try:
        if value != value:
            return default
    except Exception:
        pass
    return value


def _records(df: Any, columns: list[str], limit: int) -> list[dict[str, Any]]:
    if df is None:
        return []
    try:
        source = df.head(limit)
        iterator = source.iterrows()
    except Exception:
        return []

    output: list[dict[str, Any]] = []
    for _, row in iterator:
        record: dict[str, Any] = {}
        for column in columns:
            value = _safe_row_value(row, column)
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            record[column] = value
        output.append(record)
    return output


def _sort_records(df: Any, sort_column: str, columns: list[str], limit: int, ascending: bool = False) -> list[dict[str, Any]]:
    if df is None:
        return []
    try:
        sorted_df = df.sort_values(sort_column, ascending=ascending)
    except Exception:
        sorted_df = df
    return _records(sorted_df, columns, limit)


def _category_names(context: Mapping[str, Any]) -> list[str]:
    category_summary = context.get("category_summary")
    try:
        return [str(value) for value in category_summary["category"].dropna().tolist()]
    except Exception:
        return []


def detect_category(question: str, context: Mapping[str, Any]) -> str | None:
    normalized_question = _normalize(question)
    for category in _category_names(context):
        normalized_category = _normalize(category)
        category_words = [word for word in normalized_category.split() if word not in STOPWORDS]
        if normalized_category and normalized_category in normalized_question:
            return category
        if category_words and all(word in normalized_question for word in category_words):
            return category
    return None


def detect_terms(question: str) -> list[str]:
    normalized_question = _normalize(question)
    matches: list[str] = []
    for term, info in TERM_GLOSSARY.items():
        aliases = [term, *info["aliases"]]
        if any(_normalize(alias) in normalized_question for alias in aliases):
            matches.append(term)
    return matches


def route_question(question: str, context: Mapping[str, Any]) -> str:
    normalized_question = _normalize(question)
    terms = detect_terms(question)
    category = detect_category(question, context)

    if any(phrase in normalized_question for phrase in ["how use", "how should i use", "utilize", "navigate", "what can i do"]):
        return "usage_guide"
    if any(word in normalized_question for word in ["trend", "daily revenue", "revenue chart", "revenue trend"]):
        return "revenue_trend"
    if category and terms:
        return "category_metric_explanation"
    if category:
        return "category_summary"
    if terms:
        return "metric_glossary"
    if any(word in normalized_question for word in ["manager", "attention", "review", "risk", "recommendation", "opportunity"]):
        return "recommendation_queue"
    if _question_tokens(question):
        return "product_search"
    return "overview_summary"


def _overview_context(context: Mapping[str, Any]) -> dict[str, Any]:
    metrics = context.get("overview_metrics", {})
    category_summary = context.get("category_summary")
    opportunities = context.get("opportunities")
    return {
        "latest_date": str(metrics.get("latest_date", "")),
        "revenue_30": _coerce_float(metrics.get("revenue_30")),
        "revenue_growth": _coerce_float(metrics.get("revenue_growth")),
        "demand_30": _coerce_float(metrics.get("demand_30")),
        "demand_growth": _coerce_float(metrics.get("demand_growth")),
        "avg_margin": _coerce_float(metrics.get("avg_margin")),
        "products_tracked": int(_coerce_float(metrics.get("products_tracked"))),
        "model_ready_products": int(_coerce_float(metrics.get("model_ready_products"))),
        "active_opportunities": int(_coerce_float(metrics.get("active_opportunities"))),
        "estimated_revenue_lift": _coerce_float(metrics.get("estimated_revenue_lift")),
        "top_categories": _sort_records(
            category_summary,
            "revenue",
            ["category", "products", "revenue", "revenue_growth", "demand", "avg_margin", "elasticity"],
            6,
        ),
        "top_opportunities": _sort_records(
            opportunities,
            "revenue_lift_30",
            ["StockCode", "product_name", "category", "current_price", "suggested_price", "revenue_lift_30", "risk_level", "confidence"],
            6,
        ),
    }


def _revenue_trend_context(context: Mapping[str, Any]) -> dict[str, Any]:
    revenue_forecast = context.get("revenue_forecast")
    metrics = context.get("overview_metrics", {})
    trend = {
        "latest_date": str(metrics.get("latest_date", "")),
        "revenue_30": _coerce_float(metrics.get("revenue_30")),
        "revenue_growth": _coerce_float(metrics.get("revenue_growth")),
        "demand_30": _coerce_float(metrics.get("demand_30")),
        "demand_growth": _coerce_float(metrics.get("demand_growth")),
    }
    try:
        actual = revenue_forecast[revenue_forecast["kind"].eq("Actual")]
        forecast = revenue_forecast[revenue_forecast["kind"].eq("Forecast")]
        recent_7 = float(actual.tail(7)["revenue"].sum())
        previous_7 = float(actual.tail(14).head(7)["revenue"].sum())
        forecast_30 = float(forecast["forecast_revenue"].sum())
        trend.update(
            {
                "recent_7_day_revenue": recent_7,
                "previous_7_day_revenue": previous_7,
                "recent_7_day_growth": (recent_7 - previous_7) / previous_7 if previous_7 else 0.0,
                "forecast_30_day_revenue": forecast_30,
                "recent_actual_points": _records(actual.tail(7), ["date", "revenue", "quantity_sold"], 7),
                "forecast_points": _records(forecast.head(7), ["date", "forecast_revenue"], 7),
            }
        )
    except Exception:
        pass
    return trend


def _category_context(question: str, context: Mapping[str, Any]) -> dict[str, Any]:
    category = detect_category(question, context)
    if not category:
        return {}

    category_summary = context.get("category_summary")
    catalog = context.get("catalog")
    opportunities = context.get("opportunities")
    summary_record: dict[str, Any] = {}

    try:
        category_rows = category_summary[category_summary["category"].eq(category)]
        if not category_rows.empty:
            summary_record = _records(category_rows, ["category", "products", "revenue", "revenue_growth", "demand", "avg_margin", "elasticity", "model_ready"], 1)[0]
    except Exception:
        pass

    try:
        category_products = catalog[catalog["category"].eq(category)]
    except Exception:
        category_products = None
    try:
        category_opportunities = opportunities[opportunities["category"].eq(category)]
    except Exception:
        category_opportunities = None

    return {
        "category": category,
        "summary": summary_record,
        "top_products": _sort_records(
            category_products,
            "recent_revenue_30",
            ["StockCode", "product_name", "current_price", "recent_revenue_30", "recent_demand_30", "margin_rate", "elasticity", "confidence"],
            8,
        ),
        "top_opportunities": _sort_records(
            category_opportunities,
            "revenue_lift_30",
            ["StockCode", "product_name", "current_price", "suggested_price", "price_change_pct", "revenue_lift_30", "risk_level", "confidence"],
            8,
        ),
    }


def _product_search_context(question: str, context: Mapping[str, Any]) -> dict[str, Any]:
    tokens = _question_tokens(question)
    catalog = context.get("catalog")
    opportunities = context.get("opportunities")
    if catalog is None:
        return {"query_tokens": tokens, "matches": [], "match_count": 0}

    opportunity_lookup: dict[str, Any] = {}
    try:
        for _, row in opportunities.iterrows():
            opportunity_lookup[str(row["StockCode"])] = row
    except Exception:
        opportunity_lookup = {}

    matches: list[tuple[int, dict[str, Any]]] = []
    try:
        iterator = catalog.iterrows()
    except Exception:
        iterator = []

    for _, row in iterator:
        stock_code = str(_safe_row_value(row, "StockCode", ""))
        product_name = str(_safe_row_value(row, "product_name", ""))
        category = str(_safe_row_value(row, "category", ""))
        haystack = _normalize(f"{stock_code} {product_name} {category}")
        score = 0
        for token in tokens:
            if token in haystack:
                score += 1
            if token == _normalize(stock_code):
                score += 3
        if not tokens:
            score = 1
        if score <= 0:
            continue

        opportunity = opportunity_lookup.get(stock_code)
        record = {
            "StockCode": stock_code,
            "product_name": product_name,
            "category": category,
            "current_price": _coerce_float(_safe_row_value(row, "current_price")),
            "recent_revenue_30": _coerce_float(_safe_row_value(row, "recent_revenue_30")),
            "recent_demand_30": _coerce_float(_safe_row_value(row, "recent_demand_30")),
            "margin_rate": _coerce_float(_safe_row_value(row, "margin_rate")),
            "elasticity": _coerce_float(_safe_row_value(row, "elasticity")),
            "confidence": _coerce_float(_safe_row_value(row, "confidence")),
        }
        if opportunity is not None:
            record.update(
                {
                    "suggested_price": _coerce_float(_safe_row_value(opportunity, "suggested_price")),
                    "price_change_pct": _coerce_float(_safe_row_value(opportunity, "price_change_pct")),
                    "revenue_lift_30": _coerce_float(_safe_row_value(opportunity, "revenue_lift_30")),
                    "risk_level": str(_safe_row_value(opportunity, "risk_level", "")),
                }
            )
        matches.append((score, record))

    matches.sort(key=lambda item: (item[0], item[1].get("recent_revenue_30", 0.0)), reverse=True)
    return {
        "query_tokens": tokens,
        "match_count": len(matches),
        "matches": [record for _, record in matches[:12]],
    }


def _metric_context(question: str, context: Mapping[str, Any]) -> dict[str, Any]:
    terms = detect_terms(question)
    definitions = [
        {"term": term, "definition": TERM_GLOSSARY[term]["definition"]}
        for term in terms
    ]
    category_context = _category_context(question, context)
    return {
        "terms": definitions,
        "category_context": category_context,
    }


def _usage_context() -> dict[str, Any]:
    return {
        "pages": [
            {
                "page": "Overview",
                "use": "Start here for revenue, demand, category performance, elasticity, and a general assistant.",
            },
            {
                "page": "Product Pricing",
                "use": "Filter opportunities, inspect suggested prices, ask Gemini to explain one product, and record queue actions.",
            },
            {
                "page": "Scenario Analysis",
                "use": "Choose one product, simulate a price change, compare expected, high-demand, and volatile paths, then generate a scenario recommendation.",
            },
            {
                "page": "AI Recommendations",
                "use": "Review the opportunity queue, generate product-level AI explanations, and record manager decisions.",
            },
        ],
        "important_boundary": (
            "The app explains and records decisions, but it does not change live prices or inventory. Values are derived demo estimates."
        ),
    }


def _recommendation_queue_context(context: Mapping[str, Any]) -> dict[str, Any]:
    opportunities = context.get("opportunities")
    if opportunities is None:
        return {"opportunities": []}
    try:
        low_risk = int(opportunities["risk_level"].eq("Low").sum())
        review_count = int(opportunities["risk_level"].isin(["Medium", "High"]).sum())
        high_risk = int(opportunities["risk_level"].eq("High").sum())
    except Exception:
        low_risk = review_count = high_risk = 0
    return {
        "low_risk_count": low_risk,
        "review_count": review_count,
        "high_risk_count": high_risk,
        "highest_revenue_lift": _sort_records(
            opportunities,
            "revenue_lift_30",
            ["StockCode", "product_name", "category", "current_price", "suggested_price", "revenue_lift_30", "risk_level", "confidence"],
            8,
        ),
    }


def build_assistant_payload(question: str, context: Mapping[str, Any]) -> dict[str, Any]:
    intent = route_question(question, context)
    payload: dict[str, Any] = {
        "question": question,
        "intent": intent,
        "overview": _overview_context(context),
        "notes": [
            "All margin, elasticity, confidence, risk, and opportunity values are derived demo estimates.",
            "The assistant must not invent competitor prices, stock levels, brands, images, inventory, or external market facts.",
            "The assistant must not approve, reject, schedule, apply, or execute price changes.",
        ],
    }

    if intent == "usage_guide":
        payload["usage_guide"] = _usage_context()
    elif intent == "revenue_trend":
        payload["revenue_trend"] = _revenue_trend_context(context)
    elif intent in {"category_summary", "category_metric_explanation"}:
        payload["category"] = _category_context(question, context)
        if intent == "category_metric_explanation":
            payload["metric_definitions"] = _metric_context(question, context)
    elif intent == "metric_glossary":
        payload["metric_definitions"] = _metric_context(question, context)
    elif intent == "recommendation_queue":
        payload["recommendation_queue"] = _recommendation_queue_context(context)
    elif intent == "product_search":
        payload["product_search"] = _product_search_context(question, context)
    else:
        payload["revenue_trend"] = _revenue_trend_context(context)
        payload["recommendation_queue"] = _recommendation_queue_context(context)

    return payload


def _fallback_answer(question: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    intent = str(payload.get("intent", "overview_summary"))
    overview = payload.get("overview", {}) if isinstance(payload.get("overview"), Mapping) else {}
    referenced = ["overview metrics"]
    followups = [
        "Find doormat products and summarize them",
        "Explain price elasticity",
        "What needs manager attention today?",
    ]

    if intent == "usage_guide":
        usage = payload.get("usage_guide", {}) if isinstance(payload.get("usage_guide"), Mapping) else {}
        pages = usage.get("pages", [])
        lines = ["Use the dashboard in four passes:"]
        for page in pages:
            if isinstance(page, Mapping):
                lines.append(f"{page.get('page')}: {page.get('use')}")
        answer = " ".join(lines)
        referenced = ["navigation structure", "dashboard usage guide"]
        followups = ["What should I review first?", "Explain Scenario Analysis", "What does the AI Recommendations page do?"]
    elif intent == "product_search":
        product_search = payload.get("product_search", {}) if isinstance(payload.get("product_search"), Mapping) else {}
        matches = product_search.get("matches", [])
        if matches:
            top_lines = []
            for match in matches[:5]:
                if not isinstance(match, Mapping):
                    continue
                suggested = match.get("suggested_price")
                suggested_text = f", suggested {_fmt_money(suggested)}" if suggested is not None else ""
                top_lines.append(
                    f"{match.get('product_name')} ({match.get('StockCode')}), current {_fmt_money(match.get('current_price'))}{suggested_text}, "
                    f"recent revenue {_fmt_money(match.get('recent_revenue_30'))}, confidence {_fmt_pct(match.get('confidence'))}."
                )
            answer = f"Found {product_search.get('match_count', len(matches))} matching products. " + " ".join(top_lines)
        else:
            answer = "I could not find matching products in the catalog for that wording. Try a product keyword, SKU, or category name."
        referenced = ["catalog product search", "opportunity queue where available"]
        followups = ["Show the highest revenue matches", "Which matches have pricing opportunities?", "Summarize their risk levels"]
    elif intent in {"category_summary", "category_metric_explanation"}:
        category_payload = payload.get("category", {}) if isinstance(payload.get("category"), Mapping) else {}
        summary = category_payload.get("summary", {}) if isinstance(category_payload.get("summary"), Mapping) else {}
        category_name = category_payload.get("category", "the selected category")
        answer = (
            f"{category_name} has {int(_coerce_float(summary.get('products')))} tracked products, "
            f"{_fmt_money(summary.get('revenue'))} recent revenue, {_fmt_pct(summary.get('revenue_growth'))} revenue growth, "
            f"{_fmt_pct(summary.get('avg_margin'))} average margin, and elasticity { _coerce_float(summary.get('elasticity')):.2f}. "
            "More negative elasticity means demand is more price-sensitive; values closer to zero indicate lower sensitivity."
        )
        referenced = ["category summary", "top category products", "category opportunities"]
        followups = [f"Find products in {category_name}", f"Show opportunities for {category_name}", "Explain price elasticity"]
    elif intent == "metric_glossary":
        metric_payload = payload.get("metric_definitions", {}) if isinstance(payload.get("metric_definitions"), Mapping) else {}
        terms = metric_payload.get("terms", [])
        if terms:
            answer = " ".join(
                f"{item.get('term')}: {item.get('definition')}"
                for item in terms
                if isinstance(item, Mapping)
            )
        else:
            answer = "This dashboard shows derived demo pricing metrics such as revenue lift, elasticity, confidence, risk level, and margin guardrails."
        referenced = ["metric glossary"]
        followups = ["Explain confidence", "Explain margin guardrails", "Explain q10 and q90 forecast bands"]
    elif intent == "revenue_trend":
        trend = payload.get("revenue_trend", {}) if isinstance(payload.get("revenue_trend"), Mapping) else {}
        answer = (
            f"Recent 30-day revenue is {_fmt_money(trend.get('revenue_30'))}, "
            f"with {_fmt_pct(trend.get('revenue_growth'))} growth versus the prior period. "
            f"The last 7 days produced {_fmt_money(trend.get('recent_7_day_revenue'))}, "
            f"which is {_fmt_pct(trend.get('recent_7_day_growth'))} versus the previous 7 days. "
            f"The simple forward revenue forecast totals {_fmt_money(trend.get('forecast_30_day_revenue'))}."
        )
        referenced = ["daily revenue trend", "overview revenue metrics", "forward revenue forecast"]
        followups = ["Which categories drive revenue?", "What changed in demand?", "What opportunities can lift revenue?"]
    elif intent == "recommendation_queue":
        queue = payload.get("recommendation_queue", {}) if isinstance(payload.get("recommendation_queue"), Mapping) else {}
        answer = (
            f"The queue has {queue.get('low_risk_count', 0)} low-risk candidates and "
            f"{queue.get('review_count', 0)} medium/high-risk items requiring review. "
            "Prioritize high revenue-lift items, then check confidence, risk, and margin guardrails before recording a decision."
        )
        referenced = ["opportunity queue", "risk levels", "manager review counts"]
        followups = ["Show top opportunities", "Explain high-risk items", "Which low-risk items can be approved?"]
    else:
        answer = (
            f"The dashboard is tracking {overview.get('products_tracked', 0)} products, "
            f"{overview.get('active_opportunities', 0)} active opportunities, "
            f"{_fmt_money(overview.get('revenue_30'))} recent revenue, and "
            f"{_fmt_money(overview.get('estimated_revenue_lift'))} estimated 30-day revenue lift from opportunities."
        )

    return {
        "answer": answer,
        "summary": answer[:220],
        "referenced_data": referenced,
        "suggested_followups": followups,
        "limitations": "Fallback answer used only the deterministic dashboard payload. Values are derived demo estimates, not live market facts.",
    }


def validate_assistant_answer(value: Mapping[str, Any]) -> dict[str, Any]:
    referenced_data = value.get("referenced_data", [])
    suggested_followups = value.get("suggested_followups", [])
    if not isinstance(referenced_data, list):
        referenced_data = []
    if not isinstance(suggested_followups, list):
        suggested_followups = []
    return {
        "answer": str(value.get("answer", "")).strip(),
        "summary": str(value.get("summary", "")).strip(),
        "referenced_data": [str(item).strip() for item in referenced_data if str(item).strip()],
        "suggested_followups": [str(item).strip() for item in suggested_followups if str(item).strip()][:4],
        "limitations": str(value.get("limitations", "")).strip(),
    }


def _assistant_prompt(payload: Mapping[str, Any]) -> str:
    return (
        "You are a retail pricing dashboard analyst embedded in a Streamlit application. "
        "Answer only from the provided dashboard payload. Do not invent competitor prices, stock levels, brands, "
        "images, real costs, inventory, or external market facts. Mention when values are derived demo estimates. "
        "Be concise, practical, and manager-facing. If the payload does not contain the answer, say what is missing. "
        "Do not approve, reject, schedule, apply, or execute price changes. Return only valid JSON matching this schema:\n"
        f"{json.dumps(ANSWER_SCHEMA, indent=2)}\n\n"
        "Dashboard payload:\n"
        f"{json.dumps(dict(payload), indent=2, default=str)}"
    )


def _call_gemini(payload: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    _clear_disabled_local_proxy()
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings["api_key"])
    config = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
    )
    response = client.models.generate_content(
        model=str(settings["model"]),
        contents=_assistant_prompt(payload),
        config=config,
    )
    text = getattr(response, "text", "") or ""
    return validate_assistant_answer(_extract_json(text))


def _extract_json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Gemini returned JSON, but not a JSON object.")
    return parsed


def _call_with_timeout(payload: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_call_gemini, payload, settings)
    try:
        return future.result(timeout=float(settings["timeout_seconds"]))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _is_retryable_error(exc: Exception) -> bool:
    message = str(exc).upper()
    return any(
        token in message
        for token in ["429", "500", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMEOUT"]
    )


def _model_candidates(settings: Mapping[str, Any]) -> list[str]:
    models = [str(settings["model"])]
    models.extend(str(model) for model in settings.get("fallback_models", []))
    unique: list[str] = []
    for model in models:
        if model and model not in unique:
            unique.append(model)
    return unique


def answer_dashboard_question(question: str, context: Mapping[str, Any], root: Path | str | None = None) -> dict[str, Any]:
    payload = build_assistant_payload(question, context)
    fallback = validate_assistant_answer(_fallback_answer(question, payload))
    settings = load_gemini_settings(root)

    if not question.strip():
        return {
            "assistant": fallback,
            "fallback_used": True,
            "fallback_reason": "No question was provided.",
            "model": settings["model"],
            "intent": payload["intent"],
        }
    if not settings["enabled"]:
        return {
            "assistant": fallback,
            "fallback_used": True,
            "fallback_reason": "Gemini is disabled by ENABLE_GEMINI.",
            "model": settings["model"],
            "intent": payload["intent"],
        }
    if not settings["api_key"]:
        return {
            "assistant": fallback,
            "fallback_used": True,
            "fallback_reason": "GEMINI_API_KEY is missing.",
            "model": settings["model"],
            "intent": payload["intent"],
        }

    errors: list[str] = []
    for model in _model_candidates(settings):
        model_settings = dict(settings)
        model_settings["model"] = model
        for attempt in range(1, int(settings["retry_attempts"]) + 1):
            try:
                assistant = _call_with_timeout(payload, model_settings)
                return {
                    "assistant": assistant,
                    "fallback_used": False,
                    "fallback_reason": "",
                    "model": model,
                    "intent": payload["intent"],
                }
            except TimeoutError:
                errors.append(f"{model} attempt {attempt}: timed out after {settings['timeout_seconds']:.0f} seconds")
                retryable = True
            except Exception as exc:
                errors.append(f"{model} attempt {attempt}: {exc}")
                retryable = _is_retryable_error(exc)

            if not retryable:
                break
            if attempt < int(settings["retry_attempts"]) and float(settings["retry_backoff_seconds"]) > 0:
                time.sleep(float(settings["retry_backoff_seconds"]) * attempt)

    return {
        "assistant": fallback,
        "fallback_used": True,
        "fallback_reason": "Gemini response was unavailable after retries: " + " | ".join(errors[-4:]),
        "model": settings["model"],
        "intent": payload["intent"],
    }


__all__ = [
    "RECOMMENDED_DASHBOARD_PROMPTS",
    "answer_dashboard_question",
    "build_assistant_payload",
    "detect_category",
    "route_question",
    "validate_assistant_answer",
]
