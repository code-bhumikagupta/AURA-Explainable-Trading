"""Re-run historical decisions from their persisted original inputs."""

from __future__ import annotations

import json
from math import isclose, isfinite
from typing import Any

from aura.safety import evaluate_safety
from aura.storage import (
    get_decision,
    list_decision_replay_attempts,
    list_replay_attempts_for_decision,
    save_replay_attempt,
)
from aura.strategy import STRATEGY_VERSION, analyze_history


def persisted_replay_evidence(decision_id: str, db_path: str) -> dict[str, Any]:
    """Expose only replay checks already stored for export; do not rerun implicitly."""
    attempts = list_replay_attempts_for_decision(decision_id, db_path)
    if not attempts:
        return {
            "status": "unavailable",
            "reason": "No replay attempt is saved for this decision.",
            "attempts": [],
        }

    exported_attempts = []
    for attempt in attempts:
        raw_details = attempt.get("details_json")
        try:
            checks = json.loads(raw_details) if raw_details else None
            json.dumps(checks, allow_nan=False)
            if not isinstance(checks, list):
                raise ValueError("Replay checks are not a JSON list.")
            checks_evidence = {
                "status": "available",
                "value": checks,
                "stored_json": raw_details,
            }
        except (TypeError, ValueError, json.JSONDecodeError):
            checks_evidence = {
                "status": "unavailable",
                "value": None,
                "reason": "The stored replay-check details are missing or invalid JSON.",
                "stored_json": raw_details,
            }

        exported_attempts.append(
            {
                "id": attempt["id"],
                "decision_id": attempt["decision_id"],
                "created_at": attempt["created_at"],
                "exact_match": attempt["exact_match"],
                "total_checks": attempt["total_checks"],
                "passed_checks": attempt["passed_checks"],
                "checks": checks_evidence,
            }
        )

    return {
        "status": "available",
        "attempts": exported_attempts,
    }


def build_evidence_bundle(decision_id: str, db_path: str) -> dict[str, Any]:
    """Build a review bundle from the exact persisted decision and replay rows."""
    decision = get_decision(decision_id, db_path)
    if decision is None:
        raise KeyError(f"Decision {decision_id} was not found.")

    inputs = json.loads(decision["inputs_json"])
    calculations = json.loads(decision["calculations_json"])
    safety = json.loads(decision["safety_json"])
    replay_attempts = list_decision_replay_attempts(decision_id, db_path)

    return {
        "format": "aura-decision-evidence",
        "format_version": 1,
        # Retain every SQLite column exactly as stored, including original JSON text.
        "decision_record": decision,
        "evidence": {
            "original_inputs": inputs,
            "original_price_history": inputs.get("price_history"),
            "source": {
                "name": decision["source_name"],
                "sha256": decision["source_sha256"],
            },
            "strategy": {
                "version": decision["strategy_version"],
                "signal": decision["signal"],
                "explanation": decision["explanation"],
                "calculations": calculations,
            },
            "safety_result": safety,
            "simulated_order": {
                "status": decision["order_status"],
                "quantity": decision["order_quantity"],
            },
        },
        "replay_attempts": [
            {
                # Keep the SQLite row alongside its decoded checks for readability.
                "record": attempt,
                "checks": json.loads(attempt["details_json"]),
            }
            for attempt in replay_attempts
        ],
    }


def replay_decision(decision_id: str, db_path: str) -> dict[str, Any]:
    decision = get_decision(decision_id, db_path)
    if decision is None:
        raise KeyError(f"Decision {decision_id} was not found.")

    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, original: Any = None, replayed: Any = None) -> None:
        checks.append(
            {"name": name, "passed": bool(passed), "original": original, "replayed": replayed}
        )

    missing_evidence = []
    for field in ("inputs_json", "strategy_version", "explanation", "calculations_json", "safety_json"):
        if not decision.get(field):
            missing_evidence.append(field)

    try:
        inputs = json.loads(decision["inputs_json"]) if decision.get("inputs_json") else {}
    except (json.JSONDecodeError, TypeError):
        inputs = {}
        missing_evidence.append("valid inputs_json")

    history = inputs.get("price_history")
    if not isinstance(history, list) or not history:
        missing_evidence.append("original price history")
        add_check("Original price history is present", False, "present", "missing")
        add_check("Original evidence fields are present", False, "complete", missing_evidence)
        save_replay_attempt(decision_id, False, checks, db_path)
        return {"decision": decision, "checks": checks, "missing_evidence": missing_evidence}

    add_check("Original price history is present", True, "present", f"{len(history)} rows")
    try:
        replayed = analyze_history(history)
    except (ValueError, TypeError, KeyError) as exc:
        add_check("Strategy reruns from original inputs", False, decision["signal"], str(exc))
        add_check("Original evidence fields are present", not missing_evidence, "complete", missing_evidence)
        save_replay_attempt(decision_id, False, checks, db_path)
        return {"decision": decision, "checks": checks, "missing_evidence": missing_evidence}

    original_calculations = {}
    if decision.get("calculations_json"):
        try:
            original_calculations = json.loads(decision["calculations_json"])
        except (json.JSONDecodeError, TypeError):
            missing_evidence.append("valid calculations_json")
    add_check("Strategy reruns from original inputs", True, "available", "rerun succeeded")
    add_check("Signal matches", replayed["signal"] == decision["signal"], decision["signal"], replayed["signal"])

    calculation_fields = (
        "close",
        "previous_sma20",
        "previous_sma50",
        "sma20",
        "sma50",
        "crossover",
        "as_of_date",
        "history_rows",
    )
    for field in calculation_fields:
        original_value = original_calculations.get(field)
        replay_value = replayed["calculations"].get(field)
        if isinstance(original_value, (int, float)) and isinstance(replay_value, (int, float)):
            matches = isclose(float(original_value), float(replay_value), rel_tol=1e-9, abs_tol=1e-8)
        else:
            matches = original_value is not None and original_value == replay_value
        add_check(f"Calculation: {field}", matches, original_value, replay_value)

    explanation_matches = (
        bool(decision.get("explanation")) and replayed["explanation"] == decision["explanation"]
    )
    add_check("Explanation matches", explanation_matches, decision.get("explanation"), replayed["explanation"])

    safety_original = {}
    if decision.get("safety_json"):
        try:
            safety_original = json.loads(decision["safety_json"])
        except (json.JSONDecodeError, TypeError):
            missing_evidence.append("valid safety_json")

    safety_inputs = (
        "held_units_before",
        "requested_quantity",
        "max_order_notional",
        "max_position_value",
    )
    missing_safety_inputs = [field for field in safety_inputs if field not in inputs]
    has_accounting_evidence = all(
        field in inputs
        for field in (
            "held_cost_basis_before",
            "held_exposure_before",
            "position_accounting",
        )
    )

    if missing_safety_inputs:
        add_check("Original safety inputs are present", False, "complete", missing_safety_inputs)
    else:
        add_check("Original safety inputs are present", True, "complete", "complete")

        slippage = float(inputs.get("slippage_bps", 0.0))
        fee_rate = float(inputs.get("fee_bps", 0.0))

        safety_replay = evaluate_safety(
            signal=replayed["signal"],
            price=float(replayed["calculations"]["close"]),
            quantity=(
                0.0
                if replayed["signal"] == "HOLD"
                else float(inputs["requested_quantity"])
            ),
            held_units=float(inputs["held_units_before"]),
            max_order_notional=float(inputs["max_order_notional"]),
            max_position_value=float(inputs["max_position_value"]),
            slippage_bps=slippage if has_accounting_evidence else 0.0,
            fee_bps=fee_rate if has_accounting_evidence else 0.0,
            held_cost_basis=(
                float(inputs["held_exposure_before"])
                if has_accounting_evidence
                else None
            ),
        )

        add_check(
            "Safety allow/block result matches",
            bool(safety_original.get("allowed")) == bool(safety_replay["allowed"]),
            safety_original.get("allowed"),
            safety_replay["allowed"],
        )
        add_check(
            "Safety reason matches",
            bool(decision.get("safety_reason"))
            and safety_original.get("reason") == safety_replay["reason"]
            and decision.get("safety_reason") == safety_replay["reason"],
            decision.get("safety_reason"),
            safety_replay["reason"],
        )

        if has_accounting_evidence:
            for field in ("order_notional", "projected_position_value"):
                original_value = safety_original.get(field)
                replay_value = safety_replay.get(field)
                matches = (
                    isinstance(original_value, (int, float))
                    and isinstance(replay_value, (int, float))
                    and isclose(
                        float(original_value),
                        float(replay_value),
                        rel_tol=1e-9,
                        abs_tol=1e-8,
                    )
                )
                add_check(
                    f"Safety {field} matches",
                    matches,
                    original_value,
                    replay_value,
                )

            # Independently reconstruct the position using replayed prices
            # and execution parameters, not the stored execution amounts.
            accounting = inputs["position_accounting"]
            executed = decision.get("order_status") in (
                "SIMULATED_BUY",
                "SIMULATED_SELL",
            )
            side = replayed["signal"]
            before_units = float(inputs["held_units_before"])
            before_basis = float(inputs["held_cost_basis_before"])
            quantity = float(decision["order_quantity"])
            close = float(replayed["calculations"]["close"])

            after_units = before_units
            after_basis = before_basis

            if executed:
                if side not in ("BUY", "SELL"):
                    raise ValueError("Invalid signal for simulated execution.")

                direction = 1.0 if side == "BUY" else -1.0
                fill_price = close * (1.0 + direction * slippage / 10_000)
                gross = fill_price * quantity
                fee = gross * fee_rate / 10_000
                net = gross + fee if side == "BUY" else gross - fee

                if side == "BUY":
                    after_units += quantity
                    after_basis += net
                else:
                    after_units -= quantity
                    after_basis = (
                        before_basis * (after_units / before_units)
                        if before_units > 0 and after_units > 0
                        else 0.0
                    )

            after_units = max(0.0, after_units)
            after_basis = max(0.0, after_basis)

            accounting_replay = {
                "units_before": before_units,
                "cost_basis_before": before_basis,
                "units_after": after_units,
                "cost_basis_after": after_basis,
                "average_cost_after": (
                    after_basis / after_units if after_units > 0 else 0.0
                ),
                "market_value_after": after_units * close,
                "unrealized_pnl_after": after_units * close - after_basis,
            }

            accounting_fields = tuple(accounting_replay)
            accounting_matches = (
                isinstance(accounting, dict)
                and all(
                    field in accounting
                    and isinstance(accounting[field], (int, float))
                    and isclose(
                        float(accounting[field]),
                        float(accounting_replay[field]),
                        rel_tol=1e-9,
                        abs_tol=1e-8,
                    )
                    for field in accounting_fields
                )
            )
            add_check(
                "Position accounting matches",
                accounting_matches,
                accounting,
                accounting_replay,
            )

    # Legacy decisions without accounting evidence retain their old replay checks.

    # Verify execution costs when evidence was saved by the newer format.
    has_execution_evidence = any(
        key in inputs for key in ("slippage_bps", "fee_bps", "execution")
    )

    if has_execution_evidence:
        try:
            slippage = float(inputs["slippage_bps"])
            fee_rate = float(inputs["fee_bps"])

            if (
                not all(map(isfinite, (slippage, fee_rate)))
                or slippage < 0
                or fee_rate < 0
            ):
                raise ValueError("Invalid saved execution-cost parameters.")

            executed = decision.get("order_status") in (
                "SIMULATED_BUY",
                "SIMULATED_SELL",
            )
            side = replayed["signal"]

            if executed:
                if side not in ("BUY", "SELL"):
                    raise ValueError("Invalid signal for simulated execution.")

                direction = 1.0 if side == "BUY" else -1.0
                fill_price = float(replayed["calculations"]["close"]) * (
                    1.0 + direction * slippage / 10_000
                )
                gross_notional = fill_price * float(decision["order_quantity"])
                fee_amount = gross_notional * fee_rate / 10_000
                net_notional = (
                    gross_notional + fee_amount
                    if side == "BUY"
                    else gross_notional - fee_amount
                )
            else:
                fill_price = 0.0
                gross_notional = 0.0
                fee_amount = 0.0
                net_notional = 0.0

            execution_replay = {
                "slippage_bps": slippage,
                "fee_bps": fee_rate,
                "fill_price": fill_price,
                "gross_notional": gross_notional,
                "fee_amount": fee_amount,
                "net_notional": net_notional,
            }
            stored_execution = inputs.get("execution", {})

            execution_matches = (
                isinstance(stored_execution, dict)
                and all(
                    field in stored_execution
                    and isclose(
                        float(stored_execution[field]),
                        float(value),
                        rel_tol=1e-9,
                        abs_tol=1e-8,
                    )
                    for field, value in execution_replay.items()
                )
            )
            add_check(
                "Execution costs and fill match",
                execution_matches,
                stored_execution,
                execution_replay,
            )
        except (ValueError, TypeError, KeyError, OverflowError):
            add_check(
                "Execution costs and fill match",
                False,
                inputs.get("execution"),
                "execution replay failed",
            )
    # Legacy decisions without execution-cost fields retain their old replay checks.

    version_matches = decision.get("strategy_version") == STRATEGY_VERSION
    add_check("Strategy version matches current version", version_matches, decision.get("strategy_version"), STRATEGY_VERSION)
    add_check("Original evidence fields are present", not missing_evidence, "complete", missing_evidence)
    exact_match = all(check["passed"] for check in checks)
    replay_id = save_replay_attempt(decision_id, exact_match, checks, db_path)
    return {
        "replay_id": replay_id,
        "decision": decision,
        "replayed": replayed,
        "checks": checks,
        "missing_evidence": missing_evidence,
        "exact_match": exact_match,
    }
