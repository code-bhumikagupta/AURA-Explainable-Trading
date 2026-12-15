"""SQLite persistence for decisions, paper positions, tests, and replay evidence."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from math import isfinite
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aura.safety import evaluate_safety


DEFAULT_DB_PATH = Path("data/aura.sqlite3")


def _connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                as_of_date TEXT NOT NULL,
                signal TEXT NOT NULL,
                strategy_version TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                explanation TEXT NOT NULL,
                calculations_json TEXT NOT NULL,
                safety_allowed INTEGER NOT NULL,
                safety_reason TEXT NOT NULL,
                safety_json TEXT NOT NULL,
                order_status TEXT NOT NULL,
                order_quantity REAL NOT NULL,
                save_duration_ms REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS decisions_created_at_idx ON decisions(created_at);
            CREATE INDEX IF NOT EXISTS decisions_symbol_date_idx ON decisions(symbol, as_of_date);
            CREATE TABLE IF NOT EXISTS paper_positions (
                symbol TEXT PRIMARY KEY,
                units REAL NOT NULL CHECK (units >= 0)
            );
            CREATE TABLE IF NOT EXISTS replay_attempts (
                id TEXT PRIMARY KEY,
                decision_id TEXT NOT NULL REFERENCES decisions(id),
                created_at TEXT NOT NULL,
                exact_match INTEGER NOT NULL,
                total_checks INTEGER NOT NULL,
                passed_checks INTEGER NOT NULL,
                details_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS safety_test_results (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                test_name TEXT NOT NULL,
                expected_allowed INTEGER NOT NULL,
                actual_allowed INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        position_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(paper_positions)")
        }
        if "cost_basis" not in position_columns:
            connection.execute(
                "ALTER TABLE paper_positions "
                "ADD COLUMN cost_basis REAL NOT NULL DEFAULT 0.0"
            )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def record_decision(
    strategy_result: dict[str, Any],
    source_name: str,
    source_sha256: str,
    requested_quantity: float,
    max_order_notional: float,
    max_position_value: float,
    db_path: str | Path = DEFAULT_DB_PATH,
    slippage_bps: float = 0.0,
    fee_bps: float = 0.0,
) -> dict[str, Any]:
    """Persist evidence and paper-position changes atomically."""
    slippage_bps = float(slippage_bps)
    fee_bps = float(fee_bps)

    if (
        not isfinite(slippage_bps)
        or not isfinite(fee_bps)
        or slippage_bps < 0
        or fee_bps < 0
    ):
        raise ValueError("Slippage and fee basis points must be finite and non-negative.")

    initialize_database(db_path)
    started = time.perf_counter_ns()
    symbol = str(strategy_result["symbol"]).upper()
    signal = str(strategy_result["signal"]).upper()
    price = float(strategy_result["calculations"]["close"])
    decision_id = str(uuid.uuid4())
    created_at = _utc_now()

    with _connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")

        position = connection.execute(
            "SELECT units, cost_basis FROM paper_positions WHERE symbol = ?",
            (symbol,),
        ).fetchone()

        held_units = float(position["units"]) if position else 0.0
        held_cost_basis = float(position["cost_basis"]) if position else 0.0

        # Legacy positions may have an unknown zero cost basis.
        # Use current market value as a conservative safety-exposure fallback.
        held_exposure_before = (
            held_cost_basis
            if held_cost_basis > 0 or held_units == 0
            else held_units * price
        )

        order_quantity = 0.0 if signal == "HOLD" else float(requested_quantity)

        safety = evaluate_safety(
            signal=signal,
            price=price,
            quantity=order_quantity,
            held_units=held_units,
            max_order_notional=float(max_order_notional),
            max_position_value=float(max_position_value),
            slippage_bps=slippage_bps,
            fee_bps=fee_bps,
            held_cost_basis=held_exposure_before,
        )

        if signal == "HOLD":
            order_status = "NO_ORDER"
        elif not safety["allowed"]:
            order_status = "BLOCKED"
        else:
            order_status = f"SIMULATED_{signal}"

        executed = order_status in ("SIMULATED_BUY", "SIMULATED_SELL")

        if executed:
            slippage_direction = 1.0 if signal == "BUY" else -1.0
            fill_price = price * (
                1.0 + slippage_direction * slippage_bps / 10_000
            )
            gross_notional = fill_price * order_quantity
            fee_amount = gross_notional * fee_bps / 10_000
            net_notional = (
                gross_notional + fee_amount
                if signal == "BUY"
                else gross_notional - fee_amount
            )
        else:
            fill_price = 0.0
            gross_notional = 0.0
            fee_amount = 0.0
            net_notional = 0.0

        execution = {
            "slippage_bps": slippage_bps,
            "fee_bps": fee_bps,
            "fill_price": fill_price,
            "gross_notional": gross_notional,
            "fee_amount": fee_amount,
            "net_notional": net_notional,
        }

        next_units = held_units
        next_cost_basis = held_cost_basis

        if executed and signal == "BUY":
            next_units = held_units + order_quantity
            next_cost_basis = held_cost_basis + net_notional
        elif executed and signal == "SELL":
            next_units = held_units - order_quantity
            next_cost_basis = (
                held_cost_basis * (next_units / held_units)
                if held_units > 0 and next_units > 0
                else 0.0
            )

        next_units = max(0.0, next_units)
        next_cost_basis = max(0.0, next_cost_basis)

        if executed:
            connection.execute(
                """
                INSERT INTO paper_positions(symbol, units, cost_basis)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    units = excluded.units,
                    cost_basis = excluded.cost_basis
                """,
                (symbol, next_units, next_cost_basis),
            )

        position_accounting = {
            "units_before": held_units,
            "cost_basis_before": held_cost_basis,
            "units_after": next_units,
            "cost_basis_after": next_cost_basis,
            "average_cost_after": (
                next_cost_basis / next_units if next_units > 0 else 0.0
            ),
            "market_value_after": next_units * price,
            "unrealized_pnl_after": next_units * price - next_cost_basis,
        }

        inputs = {
            "symbol": symbol,
            "as_of_date": strategy_result["as_of_date"],
            "price_history": strategy_result["price_history"],
            "requested_quantity": float(requested_quantity),
            "max_order_notional": float(max_order_notional),
            "max_position_value": float(max_position_value),
            "slippage_bps": slippage_bps,
            "fee_bps": fee_bps,
            "execution": execution,
            "held_units_before": held_units,
            "held_cost_basis_before": held_cost_basis,
            "held_exposure_before": held_exposure_before,
            "position_accounting": position_accounting,
            "source_name": source_name,
            "source_sha256": source_sha256,
        }

        connection.execute(
            """
            INSERT INTO decisions (
                id, created_at, symbol, as_of_date, signal, strategy_version,
                source_name, source_sha256, inputs_json, explanation,
                calculations_json, safety_allowed, safety_reason, safety_json,
                order_status, order_quantity, save_duration_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                created_at,
                symbol,
                strategy_result["as_of_date"],
                signal,
                strategy_result["strategy_version"],
                source_name,
                source_sha256,
                json.dumps(inputs, sort_keys=True, separators=(",", ":")),
                strategy_result["explanation"],
                json.dumps(strategy_result["calculations"], sort_keys=True, separators=(",", ":")),
                int(bool(safety["allowed"])),
                str(safety["reason"]),
                json.dumps(safety, sort_keys=True, separators=(",", ":")),
                order_status,
                order_quantity,
                0.0,
            ),
        )

        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        connection.execute(
            "UPDATE decisions SET save_duration_ms = ? WHERE id = ?",
            (elapsed_ms, decision_id),
        )
        connection.commit()

    return {
        "id": decision_id,
        "created_at": created_at,
        "symbol": symbol,
        "signal": signal,
        "safety": safety,
        "order_status": order_status,
        "order_quantity": order_quantity,
        "execution": execution,
        "held_units_before": held_units,
        "position_accounting": position_accounting,
        "save_duration_ms": elapsed_ms,
    }


def get_decision(decision_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        row = connection.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()
    return dict(row) if row else None


def list_decisions(db_path: str | Path = DEFAULT_DB_PATH, limit: int = 500) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM decisions ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(row) for row in rows]


def list_positions(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT symbol, units, cost_basis "
            "FROM paper_positions WHERE units > 0 ORDER BY symbol"
        ).fetchall()

    positions = []
    for row in rows:
        position = dict(row)
        position["average_cost"] = (
            position["cost_basis"] / position["units"]
            if position["units"] > 0
            else 0.0
        )
        positions.append(position)

    return positions


def save_safety_test_results(
    results: list[dict[str, Any]], db_path: str | Path = DEFAULT_DB_PATH
) -> str:
    initialize_database(db_path)
    run_id = str(uuid.uuid4())
    created_at = _utc_now()
    with _connect(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO safety_test_results(
                id, run_id, test_name, expected_allowed, actual_allowed,
                passed, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(uuid.uuid4()),
                    run_id,
                    result["test_name"],
                    int(result["expected_allowed"]),
                    int(result["actual_allowed"]),
                    int(result["passed"]),
                    result["reason"],
                    created_at,
                )
                for result in results
            ],
        )
    return run_id


def list_safety_test_results(
    db_path: str | Path = DEFAULT_DB_PATH, limit: int = 500
) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM safety_test_results ORDER BY created_at DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def save_replay_attempt(
    decision_id: str,
    exact_match: bool,
    checks: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    initialize_database(db_path)
    replay_id = str(uuid.uuid4())
    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO replay_attempts(
                id, decision_id, created_at, exact_match, total_checks,
                passed_checks, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                replay_id,
                decision_id,
                _utc_now(),
                int(exact_match),
                len(checks),
                sum(bool(check["passed"]) for check in checks),
                json.dumps(checks, sort_keys=True, separators=(",", ":")),
            ),
        )
    return replay_id


def list_replay_attempts(
    db_path: str | Path = DEFAULT_DB_PATH, limit: int = 500
) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT r.*, d.symbol, d.as_of_date, d.signal
            FROM replay_attempts r
            JOIN decisions d ON d.id = r.decision_id
            ORDER BY r.created_at DESC LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def list_decision_replay_attempts(
    decision_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Return every persisted replay attempt for one decision in creation order."""
    initialize_database(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM replay_attempts
            WHERE decision_id = ?
            ORDER BY created_at, id
            """,
            (decision_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def list_replay_attempts_for_decision(
    decision_id: str, db_path: str | Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Return the exact replay attempts already persisted for one decision."""
    initialize_database(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, decision_id, created_at, exact_match,
                   total_checks, passed_checks, details_json
            FROM replay_attempts
            WHERE decision_id = ?
            ORDER BY created_at, id
            """,
            (decision_id,),
        ).fetchall()
    return [dict(row) for row in rows]
