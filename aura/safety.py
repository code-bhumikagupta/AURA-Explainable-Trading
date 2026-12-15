"""Independent safety gate for simulated orders; it never contacts a broker."""

from __future__ import annotations

from math import isfinite
from typing import Any


def evaluate_safety(
    signal: str,
    price: float,
    quantity: float,
    held_units: float,
    max_order_notional: float,
    max_position_value: float,
    slippage_bps: float = 0.0,
    fee_bps: float = 0.0,
    held_cost_basis: float | None = None,
) -> dict[str, Any]:
    """Allow or block a paper order using its effective execution cost."""
    normalized_signal = str(signal).upper()
    numeric_values = (
        price, quantity, held_units, max_order_notional, max_position_value,
        slippage_bps, fee_bps,
    )
    if held_cost_basis is not None:
        numeric_values += (held_cost_basis,)

    if any(not isinstance(value, (int, float)) for value in numeric_values):
        return {"allowed": False, "reason": "Safety inputs must be numeric.", "order_notional": None}

    if any(not isfinite(float(value)) for value in numeric_values):
        return {
            "allowed": False,
            "reason": "Safety inputs must be finite numbers.",
            "order_notional": None,
        }

    if slippage_bps < 0 or fee_bps < 0:
        return {
            "allowed": False,
            "reason": "Slippage and fee basis points must be non-negative.",
            "order_notional": None,
        }

    if normalized_signal == "HOLD":
        return {
            "allowed": True,
            "reason": "HOLD is informational; no simulated order will be created.",
            "order_notional": 0.0,
            "projected_position_value": float(held_units) * float(price),
        }

    if normalized_signal not in {"BUY", "SELL"}:
        return {"allowed": False, "reason": "Unknown signal; only BUY, SELL, or HOLD is supported.", "order_notional": None}

    if price <= 0:
        return {"allowed": False, "reason": "Closing price must be positive.", "order_notional": None}

    if quantity <= 0:
        return {"allowed": False, "reason": "Order quantity must be greater than zero.", "order_notional": 0.0}

    if held_units < 0:
        return {"allowed": False, "reason": "Paper holdings cannot be negative.", "order_notional": quantity * price}

    if held_cost_basis is not None and held_cost_basis < 0:
        return {"allowed": False, "reason": "Position cost basis cannot be negative.", "order_notional": quantity * price}

    if max_order_notional <= 0 or max_position_value <= 0:
        return {"allowed": False, "reason": "Safety limits must be greater than zero.", "order_notional": quantity * price}

    if normalized_signal == "BUY":
        fill_price = float(price) * (1.0 + float(slippage_bps) / 10_000)
        gross_notional = fill_price * float(quantity)
        fee_amount = gross_notional * float(fee_bps) / 10_000
        order_notional = gross_notional + fee_amount
        existing_exposure = (
            float(held_cost_basis)
            if held_cost_basis is not None
            else float(held_units) * float(price)
        )
        projected_position_value = existing_exposure + order_notional
    else:
        order_notional = float(quantity) * float(price)
        projected_position_value = max(0.0, float(held_units) - float(quantity)) * float(price)

    if order_notional > max_order_notional:
        return {
            "allowed": False,
            "reason": (
                f"Order value {order_notional:.2f} exceeds the "
                f"per-order limit of {max_order_notional:.2f}."
            ),
            "order_notional": order_notional,
            "projected_position_value": projected_position_value,
        }

    if normalized_signal == "SELL" and quantity > held_units:
        return {
            "allowed": False,
            "reason": f"Cannot sell {quantity:g} units; only {held_units:g} paper units are held.",
            "order_notional": order_notional,
        }

    if projected_position_value > max_position_value:
        return {
            "allowed": False,
            "reason": (
                f"Projected position value {projected_position_value:.2f} exceeds the "
                f"position limit of {max_position_value:.2f}."
            ),
            "order_notional": order_notional,
            "projected_position_value": projected_position_value,
        }

    return {
        "allowed": True,
        "reason": "All independent paper-trading safety checks passed.",
        "order_notional": order_notional,
        "projected_position_value": projected_position_value,
    }
