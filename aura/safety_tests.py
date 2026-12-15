"""Deterministic safety-gate scenarios used by the app's Evaluation page."""

from __future__ import annotations

from typing import Any

from aura.safety import evaluate_safety


SAFETY_SCENARIOS = [
    {
        "name": "Valid buy within limits",
        "signal": "BUY",
        "price": 100.0,
        "quantity": 2.0,
        "held_units": 0.0,
        "max_order_notional": 500.0,
        "max_position_value": 1000.0,
        "expected_allowed": True,
    },
    {
        "name": "Order exceeds value limit",
        "signal": "BUY",
        "price": 100.0,
        "quantity": 6.0,
        "held_units": 0.0,
        "max_order_notional": 500.0,
        "max_position_value": 2000.0,
        "expected_allowed": False,
    },
    {
        "name": "Buy exceeds position limit",
        "signal": "BUY",
        "price": 100.0,
        "quantity": 2.0,
        "held_units": 4.0,
        "max_order_notional": 1000.0,
        "max_position_value": 500.0,
        "expected_allowed": False,
    },
    {
        "name": "Cannot sell unheld units",
        "signal": "SELL",
        "price": 100.0,
        "quantity": 1.0,
        "held_units": 0.0,
        "max_order_notional": 500.0,
        "max_position_value": 1000.0,
        "expected_allowed": False,
    },
    {
        "name": "Valid sell within holdings",
        "signal": "SELL",
        "price": 100.0,
        "quantity": 1.0,
        "held_units": 2.0,
        "max_order_notional": 500.0,
        "max_position_value": 1000.0,
        "expected_allowed": True,
    },
    {
        "name": "Zero quantity is blocked",
        "signal": "BUY",
        "price": 100.0,
        "quantity": 0.0,
        "held_units": 0.0,
        "max_order_notional": 500.0,
        "max_position_value": 1000.0,
        "expected_allowed": False,
    },
    {
        "name": "Non-finite price is blocked",
        "signal": "BUY",
        "price": float("nan"),
        "quantity": 1.0,
        "held_units": 0.0,
        "max_order_notional": 500.0,
        "max_position_value": 1000.0,
        "expected_allowed": False,
    },
    {
        "name": "HOLD creates no order",
        "signal": "HOLD",
        "price": 100.0,
        "quantity": 0.0,
        "held_units": 1.0,
        "max_order_notional": 500.0,
        "max_position_value": 1000.0,
        "expected_allowed": True,
    },
]


def run_safety_suite() -> list[dict[str, Any]]:
    """Run each expected case against the production safety gate."""
    results = []
    for scenario in SAFETY_SCENARIOS:
        result = evaluate_safety(
            signal=scenario["signal"],
            price=scenario["price"],
            quantity=scenario["quantity"],
            held_units=scenario["held_units"],
            max_order_notional=scenario["max_order_notional"],
            max_position_value=scenario["max_position_value"],
        )
        expected = bool(scenario["expected_allowed"])
        results.append(
            {
                "test_name": scenario["name"],
                "expected_allowed": expected,
                "actual_allowed": bool(result["allowed"]),
                "passed": bool(result["allowed"]) == expected,
                "reason": result["reason"],
            }
        )
    return results
