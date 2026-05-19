from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping


DECISION_PATH = Path("data/recommendation_decisions.json")
ALLOWED_ACTIONS = {"approve", "reject", "schedule", "apply"}


def _coerce_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _decision_path(root: Path | str | None = None) -> Path:
    root_path = Path(root) if root is not None else Path.cwd()
    return root_path / DECISION_PATH


def read_decisions(root: Path | str | None = None) -> list[dict[str, Any]]:
    path = _decision_path(root)
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    if not isinstance(records, list):
        raise ValueError(f"Decision store must contain a JSON list: {path}")
    return records


def build_decision_record(
    payload: Mapping[str, Any],
    user_action: str,
    note: str | None = None,
) -> dict[str, Any]:
    action = str(user_action).strip().lower()
    if action not in ALLOWED_ACTIONS:
        allowed = ", ".join(sorted(ALLOWED_ACTIONS))
        raise ValueError(f"Unsupported decision action '{user_action}'. Expected one of: {allowed}")

    return {
        "StockCode": str(payload.get("StockCode", "")),
        "product_name": str(payload.get("product_name", "")),
        "current_price": _coerce_float(payload.get("current_price")),
        "suggested_price": _coerce_float(payload.get("suggested_price")),
        "risk_level": str(payload.get("risk_level", "")),
        "confidence": _coerce_float(payload.get("confidence")),
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "user_action": action,
        "note": str(note or ""),
    }


def record_decision(
    root: Path | str | None,
    payload: Mapping[str, Any],
    user_action: str,
    note: str | None = None,
) -> dict[str, Any]:
    path = _decision_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)

    records = read_decisions(root)
    record = build_decision_record(payload, user_action, note)
    records.append(record)

    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
        handle.write("\n")
    temp_path.replace(path)

    return record
