from __future__ import annotations

import json
import sqlite3
from datetime import date

import numpy as np
import pandas as pd
import pytest

from aura.evaluation import calculate_metrics
from aura.evidence_export import (
    build_decision_evidence_export,
    serialize_decision_evidence_json,
)
from aura.market_data import DataValidationError, load_csv_bytes
from aura.replay import build_evidence_bundle, replay_decision
from aura.safety import evaluate_safety
from aura.safety_tests import run_safety_suite
from aura.storage import (
    get_decision,
    list_decisions,
    list_positions,
    list_replay_attempts_for_decision,
    record_decision,
    save_safety_test_results,
)
from aura.strategy import STRATEGY_VERSION, StrategyInputError, analyze_history, run_strategy


def make_history(trend: str = "up", size: int = 90) -> list[dict[str, object]]:
    if trend == "up":
        closes = [100.0] * max(0, size - 1) + [150.0]
    elif trend == "down":
        closes = [100.0] * max(0, size - 1) + [50.0]
    else:
        closes = [100.0] * size
    return [
        {"date": day.date().isoformat(), "close": float(close)}
        for day, close in zip(pd.bdate_range("2024-01-02", periods=size), closes)
    ]


def make_frame(trend: str = "up") -> pd.DataFrame:
    history = make_history(trend)
    return pd.DataFrame(
        [{"date": row["date"], "symbol": "TEST", "close": row["close"]} for row in history]
    )


def test_csv_validation_accepts_required_columns_and_hashes_input():
    dataset = load_csv_bytes(
        b"Date,Symbol,Close\n2024-01-02,abc,100\n2024-01-03,abc,101\n",
        "prices.csv",
    )
    assert list(dataset.data["symbol"]) == ["ABC", "ABC"]
    assert dataset.source_name == "prices.csv"
    assert len(dataset.source_sha256) == 64


def test_csv_validation_accepts_date_and_close_without_volume():
    dataset = load_csv_bytes(b"Date,Close\n2024-01-02,100\n")
    assert "volume" not in dataset.data.columns

def test_csv_validation_accepts_alternative_column_names():
    dataset = load_csv_bytes(
        b"Trading Date,Ticker,Adjusted Close\n"
        b"2024-01-03,abc,101\n"
        b"2024-01-02,abc,100\n"
    )
    assert dataset.data["symbol"].tolist() == ["ABC", "ABC"]
    assert dataset.data["close"].tolist() == [100.0, 101.0]


def test_csv_validation_sorts_multiple_symbols_by_date():
    dataset = load_csv_bytes(
        b"Date,Symbol,Close\n"
        b"2024-01-03,BBB,200\n"
        b"2024-01-02,AAA,100\n"
        b"2024-01-02,BBB,190\n"
        b"2024-01-03,AAA,110\n"
    )
    assert list(zip(dataset.data["symbol"], dataset.data["date"].dt.strftime("%Y-%m-%d"))) == [
        ("AAA", "2024-01-02"),
        ("AAA", "2024-01-03"),
        ("BBB", "2024-01-02"),
        ("BBB", "2024-01-03"),
    ]


def test_csv_validation_rejects_oversized_upload():
    from aura.market_data import MAX_UPLOAD_BYTES

    content = b"x" * (MAX_UPLOAD_BYTES + 1)
    with pytest.raises(DataValidationError, match="10 MB or smaller"):
        load_csv_bytes(content)


def test_csv_validation_rejects_malformed_csv():
    with pytest.raises(DataValidationError, match="Could not read this CSV"):
        load_csv_bytes(b'Date,Close\n2024-01-02,"100\n')


@pytest.mark.parametrize(
    "content",
    [
        b"Date,Symbol\n2024-01-02,ABC\n",
        b"Date,Close\nnot-a-date,100\n",
        b"Date,Symbol,Close\n2024-01-02,ABC,100\n2024-01-02,ABC,101\n",
    ],
)
def test_csv_validation_rejects_missing_or_invalid_evidence(content):
    with pytest.raises(DataValidationError):
        load_csv_bytes(content)


@pytest.mark.parametrize(
    "close",
    [
        "",
        "not-a-number",
        "NaN",
        "inf",
        "+inf",
        "Infinity",
        "+Infinity",
        "-inf",
        "-Infinity",
        "0",
        "-1",
    ],
)
def test_csv_validation_rejects_invalid_close_values(close):
    content = f"Date,Close\n2024-01-02,{close}\n".encode()
    with pytest.raises(DataValidationError, match="positive finite closing-price"):
        load_csv_bytes(content)


def test_csv_validation_accepts_finite_positive_close():
    dataset = load_csv_bytes(b"Date,Close\n2024-01-02,0.01\n")
    assert dataset.data["close"].tolist() == [0.01]


def test_csv_validation_accepts_nonnegative_and_missing_volume_values():
    dataset = load_csv_bytes(
        b"Date,Close,Volume\n"
        b"2024-01-02,100,10\n"
        b"2024-01-03,101,0\n"
        b"2024-01-04,102,\n"
        b"2024-01-05,103,NaN\n"
    )
    assert dataset.data["volume"].iloc[:2].tolist() == [10, 0]
    assert dataset.data["volume"].iloc[2:].isna().all()


@pytest.mark.parametrize("volume", ["not-a-number", "inf", "+inf", "-inf", "Infinity", "-1"])
def test_csv_validation_rejects_invalid_volume_values_and_reports_row(volume):
    content = f"Date,Close,Volume\n2024-01-02,100,10\n2024-01-03,101,{volume}\n".encode()
    with pytest.raises(
        DataValidationError,
        match=r"Invalid volume value on CSV row\(s\): 3",
    ):
        load_csv_bytes(content)


def test_csv_validation_reports_all_invalid_volume_rows():
    content = (
        b"Date,Close,Volume\n"
        b"2024-01-02,100,10\n"
        b"2024-01-03,101,-1\n"
        b"2024-01-04,102,20\n"
        b"2024-01-05,103,inf\n"
    )
    with pytest.raises(
        DataValidationError,
        match=r"Invalid volume value on CSV row\(s\): 3, 5",
    ):
        load_csv_bytes(content)


def test_strategy_detects_upward_and_downward_crossovers():
    assert analyze_history(make_history("up"))["signal"] == "BUY"
    assert analyze_history(make_history("down"))["signal"] == "SELL"


def test_strategy_holds_when_no_crossover_occurs():
    result = analyze_history(make_history("flat"))
    assert result["signal"] == "HOLD"
    assert result["calculations"]["crossover"] == "none"
    assert "No 20-day/50-day crossover" in result["explanation"]


def test_strategy_requires_previous_and_current_50_day_averages():
    with pytest.raises(StrategyInputError, match="51 closing prices"):
        analyze_history(make_history(size=50))


@pytest.mark.parametrize(
    ("signal", "price", "quantity", "held", "allowed"),
    [
        ("BUY", 100, 2, 0, True),
        ("BUY", 100, 6, 0, False),
        ("SELL", 100, 2, 1, False),
        ("SELL", 100, 1, 2, True),
        ("HOLD", 100, 0, 0, True),
    ],
)
def test_safety_gate_enforces_independent_order_rules(signal, price, quantity, held, allowed):
    result = evaluate_safety(signal, price, quantity, held, 500, 1000)
    assert result["allowed"] is allowed
    assert result["reason"]


def test_safety_suite_uses_the_live_gate_and_all_cases_pass():
    results = run_safety_suite()
    assert len(results) >= 5
    assert all(result["passed"] for result in results)


def test_safety_gate_rejects_non_finite_values():
    result = evaluate_safety("BUY", float("nan"), 1.0, 0.0, 500.0, 1000.0)
    assert result["allowed"] is False
    assert "finite" in result["reason"]


def test_decision_is_persisted_replayable_and_updates_paper_position(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "a" * 64, 1, 5000, 20000, db_path
    )
    assert decision["order_status"] == "SIMULATED_BUY"
    positions = list_positions(db_path)
    assert len(positions) == 1
    assert positions[0]["symbol"] == "TEST"
    assert positions[0]["units"] == 1.0
    assert positions[0]["cost_basis"] == 150.0
    assert positions[0]["average_cost"] == 150.0
    replay = replay_decision(decision["id"], str(db_path))
    assert replay["exact_match"] is True
    assert list_decisions(db_path)[0]["strategy_version"] == STRATEGY_VERSION


def test_evidence_bundle_preserves_sqlite_values_and_saved_replay_checks(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "e" * 64, 1, 5000, 20000, db_path
    )
    replay_decision(decision["id"], str(db_path))

    bundle = build_evidence_bundle(decision["id"], str(db_path))

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        stored_decision = dict(
            connection.execute(
                "SELECT * FROM decisions WHERE id = ?", (decision["id"],)
            ).fetchone()
        )
        stored_replay = dict(
            connection.execute(
                "SELECT * FROM replay_attempts WHERE decision_id = ?",
                (decision["id"],),
            ).fetchone()
        )

    assert bundle["decision_record"] == stored_decision
    assert bundle["evidence"]["original_inputs"] == json.loads(stored_decision["inputs_json"])
    assert bundle["evidence"]["original_price_history"] == result["price_history"]
    assert bundle["evidence"]["source"] == {
        "name": stored_decision["source_name"],
        "sha256": stored_decision["source_sha256"],
    }
    assert bundle["evidence"]["strategy"]["calculations"] == json.loads(
        stored_decision["calculations_json"]
    )
    assert bundle["evidence"]["safety_result"] == json.loads(stored_decision["safety_json"])
    assert bundle["evidence"]["simulated_order"] == {
        "status": stored_decision["order_status"],
        "quantity": stored_decision["order_quantity"],
    }
    assert bundle["replay_attempts"][0]["record"] == stored_replay
    assert bundle["replay_attempts"][0]["checks"] == json.loads(stored_replay["details_json"])


def test_replay_reports_changed_calculation_evidence(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "d" * 64, 1, 5000, 20000, db_path
    )
    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT calculations_json FROM decisions WHERE id = ?", (decision["id"],)
        ).fetchone()
        calculations = json.loads(row[0])
        calculations["sma20"] = 999.0
        connection.execute(
            "UPDATE decisions SET calculations_json = ? WHERE id = ?",
            (json.dumps(calculations), decision["id"]),
        )
    replay = replay_decision(decision["id"], str(db_path))
    assert replay["exact_match"] is False
    assert any(
        check["name"] == "Calculation: sma20" and not check["passed"]
        for check in replay["checks"]
    )


def test_evidence_export_is_valid_json_and_matches_saved_decision(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    saved = record_decision(
        result, "prices.csv", "e" * 64, 1, 5000, 20000, db_path
    )
    replay_decision(saved["id"], str(db_path))

    exported_json = serialize_decision_evidence_json(saved["id"], db_path)
    exported = json.loads(exported_json)
    row = get_decision(saved["id"], db_path)
    inputs = json.loads(row["inputs_json"])
    calculations = json.loads(row["calculations_json"])
    safety = json.loads(row["safety_json"])
    replay_row = list_replay_attempts_for_decision(saved["id"], db_path)[0]

    assert exported["export_schema"] == "aura.decision-evidence.v1"
    assert exported["decision"]["id"] == row["id"]
    assert exported["decision"]["created_at"] == row["created_at"]
    assert exported["decision"]["signal"] == row["signal"]
    assert exported["evidence"]["source"]["sha256"]["value"] == row["source_sha256"]
    assert exported["evidence"]["original_inputs"]["stored_json"] == row["inputs_json"]
    assert exported["evidence"]["original_price_history"]["value"] == inputs["price_history"]
    assert exported["evidence"]["strategy_calculations"]["value"] == calculations
    assert exported["evidence"]["signal_explanation"]["value"] == row["explanation"]
    assert exported["evidence"]["safety_check_results"]["stored_result"]["value"] == safety
    assert exported["evidence"]["simulated_order_details"]["value"]["status"] == row["order_status"]
    assert exported["evidence"]["simulated_order_details"]["value"]["quantity"] == row["order_quantity"]
    replay_checks = exported["evidence"]["replay_check_results"]["attempts"][0]
    assert replay_checks["id"] == replay_row["id"]
    assert replay_checks["checks"]["value"] == json.loads(replay_row["details_json"])
    assert replay_checks["checks"]["stored_json"] == replay_row["details_json"]
    assert "replay_check_results" not in exported["unavailable_evidence"]


def test_evidence_export_marks_missing_inputs_and_replay_checks_unavailable(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    saved = record_decision(
        result, "prices.csv", "f" * 64, 1, 5000, 20000, db_path
    )
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE decisions SET inputs_json = '' WHERE id = ?",
            (saved["id"],),
        )

    exported = build_decision_evidence_export(saved["id"], db_path)
    evidence = exported["evidence"]
    assert evidence["original_inputs"]["status"] == "unavailable"
    assert evidence["original_price_history"]["status"] == "unavailable"
    assert evidence["replay_check_results"]["status"] == "unavailable"
    assert "original_inputs" in exported["unavailable_evidence"]
    assert "original_price_history" in exported["unavailable_evidence"]
    assert "replay_check_results" in exported["unavailable_evidence"]


def test_blocked_trade_does_not_change_holdings(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "b" * 64, 1000, 500, 20000, db_path
    )
    assert decision["order_status"] == "BLOCKED"
    assert list_positions(db_path) == []


def test_evaluation_metrics_use_saved_decisions_and_test_results(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    metrics = calculate_metrics(str(db_path))
    assert metrics["decision_count"] == 0
    assert metrics["evidence_completeness"] is None

    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    record_decision(result, "prices.csv", "c" * 64, 1, 5000, 20000, db_path)
    safety_results = run_safety_suite()
    save_safety_test_results(safety_results, db_path)

    measured = calculate_metrics(str(db_path))
    assert measured["decision_count"] == 1
    assert measured["evidence_completeness"] == 1.0
    assert measured["safety_test_accuracy"] == 1.0
    assert measured["overhead_mean_ms"] is not None
    assert np.isfinite(measured["overhead_mean_ms"])


def test_execution_costs_zero_preserve_original_fill_price(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "a" * 64, 1, 5000, 20000, db_path
    )

    execution = decision["execution"]
    close = result["calculations"]["close"]

    assert execution["slippage_bps"] == 0.0
    assert execution["fee_bps"] == 0.0
    assert execution["fill_price"] == close
    assert execution["gross_notional"] == close
    assert execution["fee_amount"] == 0.0
    assert execution["net_notional"] == close


def test_buy_slippage_increases_fill_price(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "b" * 64, 1, 5000, 20000, db_path,
        slippage_bps=100,
    )

    close = result["calculations"]["close"]
    execution = decision["execution"]

    assert decision["order_status"] == "SIMULATED_BUY"
    assert execution["fill_price"] == pytest.approx(close * 1.01)
    assert execution["fill_price"] > close


def test_sell_slippage_decreases_fill_price(tmp_path):
    db_path = tmp_path / "aura.sqlite3"

    buy_result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    record_decision(
        buy_result, "prices.csv", "c" * 64, 1, 5000, 20000, db_path
    )

    sell_result = run_strategy(make_frame("down"), "TEST", date(2024, 5, 7))
    decision = record_decision(
        sell_result, "prices.csv", "d" * 64, 1, 5000, 20000, db_path,
        slippage_bps=100,
    )

    close = sell_result["calculations"]["close"]
    execution = decision["execution"]

    assert decision["order_status"] == "SIMULATED_SELL"
    assert execution["fill_price"] == pytest.approx(close * 0.99)
    assert execution["fill_price"] < close


def test_replay_matches_nonzero_execution_costs(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "f" * 64, 1, 5000, 20000, db_path,
        slippage_bps=75,
        fee_bps=25,
    )

    replay = replay_decision(decision["id"], str(db_path))

    assert replay["exact_match"] is True
    execution_check = next(
        check for check in replay["checks"]
        if check["name"] == "Execution costs and fill match"
    )
    assert execution_check["passed"] is True


def test_legacy_decision_replays_without_execution_cost_evidence(tmp_path):
    db_path = tmp_path / "aura.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))
    decision = record_decision(
        result, "prices.csv", "9" * 64, 1, 5000, 20000, db_path
    )

    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT inputs_json FROM decisions WHERE id = ?",
            (decision["id"],),
        ).fetchone()
        inputs = json.loads(row[0])

        inputs.pop("slippage_bps")
        inputs.pop("fee_bps")
        inputs.pop("execution")

        connection.execute(
            "UPDATE decisions SET inputs_json = ? WHERE id = ?",
            (json.dumps(inputs), decision["id"]),
        )

    replay = replay_decision(decision["id"], str(db_path))

    assert replay["exact_match"] is True
    assert not any(
        check["name"] == "Execution costs and fill match"
        for check in replay["checks"]
    )

def test_buy_effective_notional_enforces_per_order_limit(tmp_path):
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))

    zero_cost = record_decision(
        result, "prices.csv", "1" * 64, 1, 150, 5000,
        tmp_path / "zero_cost.sqlite3",
    )
    adjusted_cost = record_decision(
        result, "prices.csv", "2" * 64, 1, 150, 5000,
        tmp_path / "adjusted_cost.sqlite3",
        slippage_bps=50,
        fee_bps=50,
    )

    assert zero_cost["order_status"] == "SIMULATED_BUY"
    assert adjusted_cost["order_status"] == "BLOCKED"
    assert adjusted_cost["safety"]["order_notional"] == pytest.approx(151.50375)
    assert "per-order limit" in adjusted_cost["safety"]["reason"]


def test_buy_effective_notional_enforces_position_limit(tmp_path):
    db_path = tmp_path / "position_limit.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))

    first_buy = record_decision(
        result, "prices.csv", "3" * 64, 1, 5000, 5000, db_path,
    )
    second_buy = record_decision(
        result, "prices.csv", "4" * 64, 1, 5000, 301, db_path,
        slippage_bps=100,
        fee_bps=100,
    )

    assert first_buy["order_status"] == "SIMULATED_BUY"
    assert second_buy["order_status"] == "BLOCKED"
    assert second_buy["safety"]["projected_position_value"] == pytest.approx(303.015)
    assert "position limit" in second_buy["safety"]["reason"]
    assert list_positions(db_path)[0]["units"] == 1.0


def test_buy_position_accounting_includes_slippage_and_fees(tmp_path):
    db_path = tmp_path / "position_accounting.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))

    decision = record_decision(
        result, "prices.csv", "5" * 64, 2, 5000, 20000, db_path,
        slippage_bps=100,
        fee_bps=100,
    )

    position = list_positions(db_path)[0]
    accounting = decision["position_accounting"]

    assert decision["order_status"] == "SIMULATED_BUY"
    assert decision["execution"]["fill_price"] == pytest.approx(151.5)
    assert decision["execution"]["gross_notional"] == pytest.approx(303.0)
    assert decision["execution"]["fee_amount"] == pytest.approx(3.03)
    assert decision["execution"]["net_notional"] == pytest.approx(306.03)
    assert position["units"] == 2.0
    assert position["cost_basis"] == pytest.approx(306.03)
    assert position["average_cost"] == pytest.approx(153.015)
    assert accounting["market_value_after"] == pytest.approx(300.0)
    assert accounting["unrealized_pnl_after"] == pytest.approx(-6.03)


def test_replay_reproduces_adjusted_safety_and_position_accounting(tmp_path):
    db_path = tmp_path / "adjusted_replay.sqlite3"
    result = run_strategy(make_frame("up"), "TEST", date(2024, 5, 6))

    decision = record_decision(
        result, "prices.csv", "6" * 64, 2, 5000, 20000, db_path,
        slippage_bps=75,
        fee_bps=25,
    )

    replay = replay_decision(decision["id"], str(db_path))
    check_names = {
        check["name"]: check["passed"]
        for check in replay["checks"]
    }

    assert decision["order_status"] == "SIMULATED_BUY"
    assert replay["exact_match"] is True
    assert check_names["Safety allow/block result matches"] is True
    assert check_names["Safety order_notional matches"] is True
    assert check_names["Safety projected_position_value matches"] is True
    assert check_names["Position accounting matches"] is True
