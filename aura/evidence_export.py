"""Build complete, loss-aware JSON exports from persisted decision evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aura.replay import persisted_replay_evidence
from aura.storage import get_decision


def _stored_text(value: Any, field_name: str) -> dict[str, Any]:
    if value is None or value == "":
        return {
            "status": "unavailable",
            "value": None,
            "reason": f"No {field_name} was saved with this decision.",
        }
    return {"status": "available", "value": value}


def _stored_json(value: Any, field_name: str) -> dict[str, Any]:
    if value is None or value == "":
        return {
            "status": "unavailable",
            "value": None,
            "reason": f"No {field_name} was saved with this decision.",
        }
    try:
        parsed = json.loads(value)
        json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {
            "status": "unavailable",
            "value": None,
            "reason": f"The stored {field_name} is not valid finite JSON.",
            "stored_json": value,
        }
    return {
        "status": "available",
        "value": parsed,
        "stored_json": value,
    }


def build_decision_evidence_export(
    decision_id: str, db_path: str | Path
) -> dict[str, Any]:
    """Assemble an export without calculating or filling in missing evidence."""
    decision = get_decision(decision_id, db_path)
    if decision is None:
        raise KeyError(f"Decision {decision_id} was not found.")

    unavailable: list[str] = []

    def add_unavailable(field_name: str, evidence: dict[str, Any]) -> None:
        if evidence["status"] != "available":
            unavailable.append(field_name)

    original_inputs = _stored_json(decision.get("inputs_json"), "original inputs")
    calculations = _stored_json(decision.get("calculations_json"), "strategy calculations")
    safety = _stored_json(decision.get("safety_json"), "safety-check results")
    explanation = _stored_text(decision.get("explanation"), "signal explanation")
    source_name = _stored_text(decision.get("source_name"), "source filename")
    source_hash = _stored_text(decision.get("source_sha256"), "source SHA-256 hash")

    for name, evidence in (
        ("original_inputs", original_inputs),
        ("strategy_calculations", calculations),
        ("safety_check_results", safety),
        ("signal_explanation", explanation),
        ("source.filename", source_name),
        ("source.sha256", source_hash),
    ):
        add_unavailable(name, evidence)

    input_values = (
        original_inputs["value"]
        if original_inputs["status"] == "available"
        else None
    )
    history = input_values.get("price_history") if isinstance(input_values, dict) else None
    if isinstance(history, list) and history:
        price_history = {"status": "available", "value": history}
    else:
        price_history = {
            "status": "unavailable",
            "value": None,
            "reason": "The saved original inputs do not contain a price-history list.",
        }
    add_unavailable("original_price_history", price_history)

    order_fields = {
        "status": decision.get("order_status"),
        "quantity": decision.get("order_quantity"),
    }
    if order_fields["status"] is None or order_fields["quantity"] is None:
        order_evidence = {
            "status": "unavailable",
            "value": order_fields,
            "reason": "The simulated order status or quantity was not saved.",
        }
    else:
        order_evidence = {"status": "available", "value": order_fields}
    add_unavailable("simulated_order_details", order_evidence)

    if isinstance(input_values, dict):
        execution_data = input_values.get("execution")
    else:
        execution_data = None

    if isinstance(execution_data, dict):
        execution_evidence = {
            "status": "available",
            "value": execution_data,
        }
    else:
        execution_evidence = {
            "status": "unavailable",
            "value": None,
            "reason": "No execution-cost evidence was saved with this decision.",
        }
    add_unavailable("execution_details", execution_evidence)

    replay_checks = persisted_replay_evidence(decision_id, str(db_path))
    if replay_checks["status"] != "available":
        unavailable.append("replay_check_results")
    else:
        for index, attempt in enumerate(replay_checks["attempts"]):
            if attempt["checks"]["status"] != "available":
                unavailable.append(f"replay_check_results.attempts[{index}].checks")

    decision_fields = {
        field: decision.get(field)
        for field in (
            "id",
            "created_at",
            "symbol",
            "as_of_date",
            "signal",
            "strategy_version",
            "source_name",
            "source_sha256",
            "explanation",
            "safety_allowed",
            "safety_reason",
            "order_status",
            "order_quantity",
            "save_duration_ms",
        )
    }

    return {
        "export_schema": "aura.decision-evidence.v1",
        "decision": decision_fields,
        "evidence": {
            "source": {
                "filename": source_name,
                "sha256": source_hash,
            },
            "original_inputs": original_inputs,
            "original_price_history": price_history,
            "strategy_calculations": calculations,
            "signal_explanation": explanation,
            "safety_check_results": {
                "stored_result": safety,
                "recorded_allowed": decision.get("safety_allowed"),
                "recorded_reason": _stored_text(
                    decision.get("safety_reason"), "safety reason"
                ),
            },
            "simulated_order_details": order_evidence,
            "execution_details": execution_evidence,
            "replay_check_results": replay_checks,
        },
        "unavailable_evidence": unavailable,
    }


def serialize_decision_evidence_json(decision_id: str, db_path: str | Path) -> str:
    """Serialize an export as strict, standards-compliant JSON."""
    export = build_decision_evidence_export(decision_id, db_path)
    return json.dumps(export, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
