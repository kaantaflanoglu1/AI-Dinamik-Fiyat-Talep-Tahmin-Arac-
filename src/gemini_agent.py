from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping


RECOMMENDED_ACTIONS = {"approve", "review", "reject", "monitor"}
GUARDRAIL_STATUSES = {"pass", "warning", "fail"}
DEFAULT_MODEL = "gemini-3-flash-preview"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_RETRY_ATTEMPTS = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 1.5
PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
DISABLED_LOCAL_PROXY_MARKERS = ("127.0.0.1:9", "localhost:9")


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_bool(value: str | None, default: bool = True) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() not in {"0", "false", "no", "off", "disabled"}


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _clear_disabled_local_proxy() -> None:
    for key in PROXY_ENV_KEYS:
        value = os.environ.get(key, "")
        if any(marker in value for marker in DISABLED_LOCAL_PROXY_MARKERS):
            os.environ.pop(key, None)


def load_gemini_settings(root: Path | str | None = None) -> dict[str, Any]:
    root_path = Path(root) if root is not None else Path.cwd()
    _clear_disabled_local_proxy()

    try:
        from dotenv import load_dotenv

        load_dotenv(root_path / ".env", override=False)
    except ImportError:
        _load_env_file(root_path / ".env")

    api_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if api_key.lower() in {"your_key_here", "placeholder", "your_api_key_here"}:
        api_key = ""
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    fallback_models = [
        item.strip()
        for item in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",")
        if item.strip()
    ]
    timeout = _coerce_float(os.getenv("GEMINI_TIMEOUT_SECONDS"), DEFAULT_TIMEOUT_SECONDS)
    attempts = int(_coerce_float(os.getenv("GEMINI_RETRY_ATTEMPTS"), DEFAULT_RETRY_ATTEMPTS))
    backoff = _coerce_float(os.getenv("GEMINI_RETRY_BACKOFF_SECONDS"), DEFAULT_RETRY_BACKOFF_SECONDS)
    return {
        "enabled": _coerce_bool(os.getenv("ENABLE_GEMINI"), True),
        "api_key": api_key,
        "model": model,
        "fallback_models": fallback_models,
        "timeout_seconds": max(timeout, 1.0),
        "retry_attempts": max(attempts, 1),
        "retry_backoff_seconds": max(backoff, 0.0),
    }


def _margin_status(payload: Mapping[str, Any]) -> tuple[str, str]:
    margin_rate = _coerce_float(payload.get("scenario_margin_rate"), None)
    min_margin_rate = _coerce_float(payload.get("min_margin_rate"), None)
    suggested_price = _coerce_float(payload.get("suggested_price"))
    unit_cost = _coerce_float(payload.get("unit_cost"))

    if suggested_price <= unit_cost:
        return "fail", "Suggested price is at or below the derived demo unit cost."
    if margin_rate is None or min_margin_rate is None:
        return "warning", "Margin guardrail inputs are incomplete in the simulation payload."
    if margin_rate < min_margin_rate:
        return "fail", f"Scenario margin {margin_rate * 100:.0f}% is below the derived guardrail of {min_margin_rate * 100:.0f}%."
    if margin_rate - min_margin_rate < 0.03:
        return "warning", f"Scenario margin {margin_rate * 100:.0f}% is close to the derived guardrail of {min_margin_rate * 100:.0f}%."
    return "pass", f"Scenario margin {margin_rate * 100:.0f}% clears the derived guardrail of {min_margin_rate * 100:.0f}%."


def _risk_status(risk_level: str) -> tuple[str, str]:
    risk = risk_level.strip().title()
    if risk == "High":
        return "fail", "High risk requires manager review and must not be auto-applied."
    if risk == "Medium":
        return "warning", "Medium risk should be reviewed before any price action."
    return "pass", "Low risk is inside the current demo guardrail envelope."


def _confidence_status(confidence: float) -> tuple[str, str]:
    if confidence < 0.70:
        return "fail", f"Confidence is {confidence * 100:.0f}%, below the 70% review threshold."
    if confidence < 0.80:
        return "warning", f"Confidence is {confidence * 100:.0f}%, so manager review is prudent."
    return "pass", f"Confidence is {confidence * 100:.0f}% based on derived demo signals."


def _revenue_status(revenue_lift: float) -> tuple[str, str]:
    if revenue_lift > 0:
        return "pass", f"Expected 30-day revenue lift is positive at ${revenue_lift:,.0f}."
    if revenue_lift < 0:
        return "fail", f"Expected 30-day revenue lift is negative at ${revenue_lift:,.0f}."
    return "warning", "Expected 30-day revenue lift is neutral in the simulation."


def local_fallback_recommendation(payload: Mapping[str, Any]) -> dict[str, Any]:
    product_name = str(payload.get("product_name", "Selected product"))
    stock_code = str(payload.get("StockCode", ""))
    risk_level = str(payload.get("risk_level", "Medium")).strip().title()
    confidence = _coerce_float(payload.get("confidence"))
    revenue_lift = _coerce_float(payload.get("revenue_lift_30"))
    margin_lift = _coerce_float(payload.get("margin_lift_30"))
    price_change = _coerce_float(payload.get("price_change_pct"))
    demand_change = _coerce_float(payload.get("demand_change_pct"))
    elasticity = _coerce_float(payload.get("elasticity"))
    forecast_scenarios = payload.get("forecast_scenarios")
    scenario_payload = forecast_scenarios if isinstance(forecast_scenarios, Mapping) else {}

    def scenario_value(name: str, field: str) -> float:
        item = scenario_payload.get(name, {})
        if not isinstance(item, Mapping):
            return 0.0
        return _coerce_float(item.get(field))

    expected_demand = scenario_value("expected_forecast", "demand_30")
    expected_revenue = scenario_value("expected_forecast", "revenue_30")
    expected_peak = scenario_value("expected_forecast", "peak_daily_demand")
    high_demand = scenario_value("high_demand_forecast", "demand_30")
    high_revenue = scenario_value("high_demand_forecast", "revenue_30")
    high_peak = scenario_value("high_demand_forecast", "peak_daily_demand")
    volatile_demand = scenario_value("simulated_volatile_demand", "demand_30")
    volatile_revenue = scenario_value("simulated_volatile_demand", "revenue_30")
    volatile_peak = scenario_value("simulated_volatile_demand", "peak_daily_demand")
    q10_demand = scenario_value("typical_volatile_uncertainty_range", "q10_demand_30")
    q90_demand = scenario_value("typical_volatile_uncertainty_range", "q90_demand_30")
    q10_revenue = scenario_value("typical_volatile_uncertainty_range", "q10_revenue_30")
    q90_revenue = scenario_value("typical_volatile_uncertainty_range", "q90_revenue_30")

    margin_status, margin_detail = _margin_status(payload)
    risk_status, risk_detail = _risk_status(risk_level)
    confidence_status, confidence_detail = _confidence_status(confidence)
    revenue_status, revenue_detail = _revenue_status(revenue_lift)

    if margin_status == "fail":
        recommended_action = "reject" if revenue_lift <= 0 else "review"
    elif risk_level == "High":
        recommended_action = "review"
    elif confidence < 0.70:
        recommended_action = "review" if revenue_lift > 0 else "monitor"
    elif revenue_lift > 0 and risk_level == "Low":
        recommended_action = "approve"
    elif revenue_lift < 0:
        recommended_action = "reject"
    elif risk_level == "Medium":
        recommended_action = "review"
    else:
        recommended_action = "monitor"

    direction = "increase" if price_change > 0.005 else "decrease" if price_change < -0.005 else "hold"
    summary = (
        f"{product_name} ({stock_code}) has a derived demo {direction} scenario with "
        f"${revenue_lift:,.0f} expected 30-day revenue lift and {risk_level.lower()} risk."
    )

    reasoning = [
        f"The simulated price change is {price_change * 100:+.1f}% with demand impact of {demand_change * 100:+.1f}%.",
        f"Derived elasticity is {elasticity:.2f}, so demand response is estimated from demo category behavior.",
        revenue_detail,
        f"Expected 30-day margin lift is ${margin_lift:,.0f} in the provided simulation payload.",
    ]
    if expected_demand > 0:
        reasoning.append(
            f"Forecast scenarios show {expected_demand:,.0f} expected units, "
            f"{high_demand:,.0f} units in the high-demand planning case, and "
            f"{volatile_demand:,.0f} units in one residual-simulated path."
        )
        reasoning.append(
            f"At the selected price, scenario revenues are ${expected_revenue:,.0f} expected, "
            f"${high_revenue:,.0f} high-demand, and ${volatile_revenue:,.0f} volatile-path."
        )

    key_risks: list[str] = []
    if risk_level == "High":
        key_risks.append("High risk classification prevents any auto-apply recommendation.")
    if confidence < 0.70:
        key_risks.append("Confidence is below 70%, so the scenario should stay in review or monitoring.")
    if margin_status != "pass":
        key_risks.append(margin_detail)
    if demand_change < -0.10:
        key_risks.append("Demand decline is material in the scenario output.")
    if expected_demand > 0 and high_demand > expected_demand * 1.5:
        key_risks.append("The high-demand planning scenario is much higher than expected demand, so capacity and stock readiness should be checked.")
    if expected_peak > 0 and volatile_peak > expected_peak * 1.75:
        key_risks.append("The residual-simulated path contains a daily spike well above the expected peak.")
    if expected_demand > 0 and q90_demand > expected_demand * 1.5:
        key_risks.append("The upper volatile range is materially above expected demand, so the price move should be stress-tested.")
    if not key_risks:
        key_risks.append("No major guardrail breach is visible in the provided demo payload.")

    if expected_demand <= 0:
        scenario_status = "warning"
        scenario_detail = "Forecast scenario data was not available in the payload."
    elif high_demand > expected_demand * 1.8 or q90_demand > expected_demand * 1.8:
        scenario_status = "warning"
        scenario_detail = "High-demand or upper volatile demand is substantially above the expected forecast."
    else:
        scenario_status = "pass"
        scenario_detail = "Demand scenarios are present and do not show an extreme gap versus expected demand."

    return {
        "summary": summary,
        "recommended_action": recommended_action,
        "confidence_explanation": confidence_detail,
        "reasoning": reasoning,
        "key_risks": key_risks,
        "guardrail_checks": [
            {"name": "Risk level", "status": risk_status, "detail": risk_detail},
            {"name": "Margin guardrail", "status": margin_status, "detail": margin_detail},
            {"name": "Confidence threshold", "status": confidence_status, "detail": confidence_detail},
            {"name": "Revenue lift", "status": revenue_status, "detail": revenue_detail},
            {"name": "Forecast scenarios", "status": scenario_status, "detail": scenario_detail},
        ],
        "manager_note": (
            "This recommendation is explanatory only. Validate business rules, approval state, and audit requirements before changing price."
        ),
    }


def _schema_prompt(payload: Mapping[str, Any]) -> str:
    schema = {
        "summary": "string",
        "recommended_action": "approve | review | reject | monitor",
        "confidence_explanation": "string",
        "reasoning": ["string"],
        "key_risks": ["string"],
        "guardrail_checks": [
            {
                "name": "string",
                "status": "pass | warning | fail",
                "detail": "string",
            }
        ],
        "manager_note": "string",
    }
    return (
        "Act as a retail pricing strategy assistant. Explain only from the provided simulation payload. "
        "Do not invent competitor prices, stock levels, brands, images, inventory, costs, or external market facts. "
        "Mention when values are derived demo estimates. Be concise and executive-facing. "
        "The agent must not approve, reject, schedule, apply, or execute price changes; it only recommends an action. "
        "When forecast_scenarios is present, explicitly compare expected/base demand, high-demand planning demand, "
        "the simulated volatile realization, and the typical volatile q10-q90 range. "
        "Use those values to explain whether the manager should prepare for spikes, stress-test inventory or capacity, "
        "or keep the pricing move conservative. "
        "Business rules: if risk_level is High, never recommend auto-apply or approve. "
        "If the margin guardrail fails, recommend reject or review. "
        "If confidence is below 70%, recommend review or monitor. "
        "If expected revenue lift is positive and risk_level is Low, recommend approve. "
        "Return only valid JSON matching this schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Simulation payload:\n"
        f"{json.dumps(dict(payload), indent=2, default=str)}"
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Gemini returned JSON, but not a JSON object.")
    return value


def validate_recommendation(value: Mapping[str, Any]) -> dict[str, Any]:
    action = str(value.get("recommended_action", "")).strip().lower()
    if action not in RECOMMENDED_ACTIONS:
        raise ValueError("Invalid recommended_action in Gemini response.")

    reasoning = value.get("reasoning")
    risks = value.get("key_risks")
    guardrails = value.get("guardrail_checks")
    if not isinstance(reasoning, list) or not all(isinstance(item, str) for item in reasoning):
        raise ValueError("Invalid reasoning list in Gemini response.")
    if not isinstance(risks, list) or not all(isinstance(item, str) for item in risks):
        raise ValueError("Invalid key_risks list in Gemini response.")
    if not isinstance(guardrails, list) or not guardrails:
        raise ValueError("Invalid guardrail_checks in Gemini response.")

    normalized_guardrails: list[dict[str, str]] = []
    for check in guardrails:
        if not isinstance(check, Mapping):
            raise ValueError("Invalid guardrail check item in Gemini response.")
        status = str(check.get("status", "")).strip().lower()
        if status not in GUARDRAIL_STATUSES:
            raise ValueError("Invalid guardrail status in Gemini response.")
        normalized_guardrails.append(
            {
                "name": str(check.get("name", "")).strip(),
                "status": status,
                "detail": str(check.get("detail", "")).strip(),
            }
        )

    return {
        "summary": str(value.get("summary", "")).strip(),
        "recommended_action": action,
        "confidence_explanation": str(value.get("confidence_explanation", "")).strip(),
        "reasoning": [item.strip() for item in reasoning if item.strip()],
        "key_risks": [item.strip() for item in risks if item.strip()],
        "guardrail_checks": normalized_guardrails,
        "manager_note": str(value.get("manager_note", "")).strip(),
    }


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
        contents=_schema_prompt(payload),
        config=config,
    )
    text = getattr(response, "text", "") or ""
    return validate_recommendation(_extract_json_object(text))


def _call_gemini_with_timeout(payload: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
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
        for token in [
            "429",
            "500",
            "503",
            "504",
            "RESOURCE_EXHAUSTED",
            "INTERNAL",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "TIMED OUT",
        ]
    )


def _model_candidates(settings: Mapping[str, Any]) -> list[str]:
    models = [str(settings["model"])]
    models.extend(str(model) for model in settings.get("fallback_models", []))

    unique_models: list[str] = []
    for model in models:
        if model and model not in unique_models:
            unique_models.append(model)
    return unique_models


def generate_recommendation(payload: Mapping[str, Any], root: Path | str | None = None) -> dict[str, Any]:
    fallback = validate_recommendation(local_fallback_recommendation(payload))
    settings = load_gemini_settings(root)

    if not settings["enabled"]:
        return {
            "recommendation": fallback,
            "fallback_used": True,
            "fallback_reason": "Gemini is disabled by ENABLE_GEMINI.",
            "model": settings["model"],
        }
    if not settings["api_key"]:
        return {
            "recommendation": fallback,
            "fallback_used": True,
            "fallback_reason": "GEMINI_API_KEY is missing.",
            "model": settings["model"],
        }

    errors: list[str] = []
    for model in _model_candidates(settings):
        model_settings = dict(settings)
        model_settings["model"] = model
        for attempt in range(1, int(settings["retry_attempts"]) + 1):
            try:
                recommendation = _call_gemini_with_timeout(payload, model_settings)
                return {
                    "recommendation": recommendation,
                    "fallback_used": False,
                    "fallback_reason": "",
                    "model": model,
                }
            except TimeoutError as exc:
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
        "recommendation": fallback,
        "fallback_used": True,
        "fallback_reason": "Gemini response was unavailable after retries: " + " | ".join(errors[-4:]),
        "model": settings["model"],
    }


__all__ = [
    "generate_recommendation",
    "load_gemini_settings",
    "local_fallback_recommendation",
    "validate_recommendation",
]
