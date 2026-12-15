from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aura.evaluation import calculate_metrics
from aura.evidence_export import serialize_decision_evidence_json
from aura.market_data import DataValidationError, MarketDataset, load_csv_bytes
from aura.replay import replay_decision
from aura.safety_tests import run_safety_suite
from aura.storage import (
    DEFAULT_DB_PATH,
    get_decision,
    list_decisions,
    list_positions,
    list_replay_attempts,
    list_safety_test_results,
    record_decision,
    save_safety_test_results,
)
from aura.strategy import (
    FAST_WINDOW,
    MINIMUM_HISTORY,
    SLOW_WINDOW,
    StrategyInputError,
    chart_data,
    run_strategy,
)


st.set_page_config(page_title="AURA | Decision audit", page_icon="A", layout="wide")
DB_PATH = Path(os.environ.get("AURA_DB_PATH", str(DEFAULT_DB_PATH)))
SAMPLE_PATH = Path("data/SAMPLE_SYNTHETIC_DEMO_NOT_LIVE.csv")


@st.cache_data(show_spinner=False)
def parse_csv(content: bytes, name: str) -> MarketDataset:
    return load_csv_bytes(content, name)


def fmt_percent(value: float | None) -> str:
    return "Not measured yet" if value is None else f"{value:.1%}"


def fmt_ms(value: float | None) -> str:
    return "Not measured yet" if value is None else f"{value:.3f} ms"


def show_safety(safety: dict[str, Any]) -> None:
    if safety["allowed"]:
        st.success(f"Allowed — {safety['reason']}")
    else:
        st.error(f"Blocked — {safety['reason']}")


st.title("AURA")
st.caption("Auditable User-Readable Agents · Explainable paper-trading research")
st.warning(
    "Historical data and simulated trades only. AURA has no broker connection and cannot place real orders."
)

with st.sidebar:
    st.header("Workspace")
    page = st.radio(
        "Dashboard",
        [
            "Overview",
            "Market Charts",
            "Decision Explanations",
            "Safety Center",
            "Evidence Explorer",
            "Historical Replay",
            "Evaluation",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    data_mode = st.radio("Market data", ["Sample CSV", "Upload CSV"])
    uploaded_file = None
    dataset: MarketDataset | None = None
    data_error: str | None = None
    if data_mode == "Sample CSV":
        try:
            dataset = parse_csv(SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name)
            st.caption("Synthetic demonstration data — not live market data.")
        except (OSError, DataValidationError) as exc:
            data_error = str(exc)
    else:
        uploaded_file = st.file_uploader(
            "Choose historical prices",
            type=["csv"],
            help="CSV needs Date and Close columns. Symbol is optional. Maximum size: 10 MB.",
        )
        if uploaded_file is not None:
            try:
                dataset = parse_csv(uploaded_file.getvalue(), uploaded_file.name)
                st.caption(f"Loaded: {dataset.source_name}")
            except DataValidationError as exc:
                data_error = str(exc)
    if data_error:
        st.error(data_error)
    if dataset is not None:
        st.caption(f"{len(dataset.data):,} rows · {dataset.data['symbol'].nunique()} symbols")


def require_dataset() -> MarketDataset | None:
    if dataset is None:
        if data_mode == "Upload CSV" and uploaded_file is None:
            st.info("Upload a CSV in the sidebar to use this page.")
        return None
    return dataset


def choose_symbol(data: pd.DataFrame, key: str = "symbol") -> str:
    symbols = sorted(data["symbol"].unique().tolist())
    return st.selectbox("Symbol", symbols, key=key)


def price_figure(data: pd.DataFrame, symbol: str, as_of: str | None = None) -> go.Figure:
    frame = chart_data(data, symbol)
    if as_of:
        frame = frame.loc[frame["date"] <= pd.Timestamp(as_of)]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["close"],
            name="Close",
            mode="lines",
            line={"width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(x=frame["date"], y=frame["sma20"], name="20-day SMA", mode="lines")
    )
    figure.add_trace(
        go.Scatter(x=frame["date"], y=frame["sma50"], name="50-day SMA", mode="lines")
    )
    figure.update_layout(
        height=420,
        margin={"l": 12, "r": 12, "t": 16, "b": 12},
        xaxis_title="Trading date",
        yaxis_title="Closing price",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    return figure


def decision_table_rows(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Created (UTC)": record["created_at"],
                "Symbol": record["symbol"],
                "As of": record["as_of_date"],
                "Signal": record["signal"],
                "Safety": "Allowed" if record["safety_allowed"] else "Blocked",
                "Paper order": record["order_status"],
                "Decision ID": record["id"],
            }
            for record in records
        ]
    )


def render_overview() -> None:
    st.subheader("Overview")
    records = list_decisions(DB_PATH, limit=1000)
    positions = list_positions(DB_PATH)
    total_units = sum(float(position["units"]) for position in positions)
    col1, col2, col3 = st.columns(3)
    col1.metric("Recorded decisions", f"{len(records):,}")
    col2.metric("Symbols with paper holdings", str(len(positions)))
    col3.metric("Paper units held", f"{total_units:g}")

    active_dataset = require_dataset()
    if active_dataset is not None:
        data = active_dataset.data
        st.markdown("#### Latest signal by symbol")
        latest_rows = []
        for symbol in sorted(data["symbol"].unique()):
            last_date = data.loc[data["symbol"] == symbol, "date"].max()
            try:
                result = run_strategy(data, symbol, last_date)
                latest_rows.append(
                    {
                        "Symbol": symbol,
                        "As of": result["as_of_date"],
                        "Signal": result["signal"],
                        "Close": result["calculations"]["close"],
                        "20-day SMA": result["calculations"]["sma20"],
                        "50-day SMA": result["calculations"]["sma50"],
                    }
                )
            except StrategyInputError as exc:
                latest_rows.append({"Symbol": symbol, "Status": str(exc)})
        st.dataframe(pd.DataFrame(latest_rows), use_container_width=True, hide_index=True)
        symbol = choose_symbol(data, "overview-symbol")
        st.plotly_chart(price_figure(data, symbol), use_container_width=True)
    else:
        st.info("Choose sample data or upload a CSV to see current calculations.")

    st.markdown("#### Recent decisions")
    if records:
        st.dataframe(
            decision_table_rows(records[:10]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No decisions have been saved yet.")


def render_market_charts() -> None:
    st.subheader("Market Charts")
    active_dataset = require_dataset()
    if active_dataset is None:
        return
    data = active_dataset.data
    symbol = choose_symbol(data, "charts-symbol")
    frame = chart_data(data, symbol)
    st.plotly_chart(price_figure(data, symbol), use_container_width=True)
    valid_rows = int(frame["sma50"].notna().sum())
    left, right = st.columns(2)
    left.metric("Available closing prices", f"{len(frame):,}")
    right.metric("Rows with a 50-day SMA", f"{valid_rows:,}")
    if "volume" in data.columns:
        volume = data.loc[data["symbol"] == symbol, ["date", "volume"]].dropna()
        if not volume.empty:
            fig = go.Figure(
                go.Bar(x=volume["date"], y=volume["volume"], name="Volume")
            )
            fig.update_layout(height=250, margin={"l": 12, "r": 12, "t": 16, "b": 12})
            st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"The crossover uses a {FAST_WINDOW}-day and {SLOW_WINDOW}-day simple moving average. "
        f"At least {MINIMUM_HISTORY} observations are needed to compare the current and prior 50-day averages."
    )


def render_decision_explanations() -> None:
    st.subheader("Decision Explanations")
    active_dataset = require_dataset()
    if active_dataset is None:
        return
    data = active_dataset.data
    symbol = choose_symbol(data, "decision-symbol")
    available_dates = sorted(
        data.loc[data["symbol"] == symbol, "date"].dt.date.unique().tolist()
    )
    as_of = st.selectbox("Evaluate through date", available_dates, index=len(available_dates) - 1)
    quantity = st.number_input("Paper order quantity", min_value=0.0, value=1.0, step=1.0)
    cost_col1, cost_col2 = st.columns(2)
    slippage_bps = cost_col1.number_input(
        "Slippage (basis points)", min_value=0.0, value=0.0, step=0.5,
        help="Simulated price impact. 100 basis points = 1%."
    )
    fee_bps = cost_col2.number_input(
        "Execution fee (basis points)", min_value=0.0, value=0.0, step=0.5,
        help="Simulated transaction fee. 100 basis points = 1%."
    )
    limit_col1, limit_col2 = st.columns(2)
    max_order = limit_col1.number_input(
        "Per-order value limit", min_value=1.0, value=5000.0, step=500.0
    )
    max_position = limit_col2.number_input(
        "Per-symbol position value limit", min_value=1.0, value=20000.0, step=1000.0
    )
    try:
        result = run_strategy(data, symbol, as_of)
    except StrategyInputError as exc:
        st.info(str(exc))
        return

    st.markdown(f"### {result['signal']}")
    st.write(result["explanation"])
    calculations = result["calculations"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Closing price", f"{calculations['close']:.4f}")
    col2.metric("20-day SMA", f"{calculations['sma20']:.4f}")
    col3.metric("50-day SMA", f"{calculations['sma50']:.4f}")
    with st.expander("Show full strategy calculations"):
        st.json(calculations)
    st.plotly_chart(price_figure(data, symbol, str(as_of)), use_container_width=True)

    if st.button("Run safety gate and save decision", type="primary"):
        try:
            saved = record_decision(
                strategy_result=result,
                source_name=active_dataset.source_name,
                source_sha256=active_dataset.source_sha256,
                requested_quantity=float(quantity),
                max_order_notional=float(max_order),
                max_position_value=float(max_position),
                db_path=DB_PATH,
                slippage_bps=float(slippage_bps),
                fee_bps=float(fee_bps),
            )
            st.session_state["last_decision_id"] = saved["id"]
            st.success(
                f"Decision saved · {saved['order_status']} · ID {saved['id']} · "
                f"evidence write prep {saved['save_duration_ms']:.3f} ms"
            )
            show_safety(saved["safety"])
            st.caption("Paper positions change only for an allowed simulated BUY or SELL.")
        except (OSError, ValueError) as exc:
            st.error(f"Decision was not saved: {exc}")


def render_safety_center() -> None:
    st.subheader("Safety Center")
    st.write(
        "The safety gate runs after the crossover strategy and can block a simulated order "
        "without changing the strategy's BUY, SELL, or HOLD signal."
    )
    st.markdown(
        "- Rejects unknown signals, non-positive prices or quantities, and invalid limits.\n"
        "- Blocks orders above the per-order notional limit.\n"
        "- Blocks buys that exceed the per-symbol paper position limit.\n"
        "- Blocks sells larger than the current paper holdings.\n"
        "- HOLD is recorded as informational and never creates an order."
    )
    positions = list_positions(DB_PATH)
    st.markdown("#### Current paper positions")
    if positions:
        st.dataframe(pd.DataFrame(positions), use_container_width=True, hide_index=True)
    else:
        st.caption("No simulated positions are currently held.")

    records = list_decisions(DB_PATH, limit=100)
    st.markdown("#### Recent safety decisions")
    if records:
        safety_rows = [
            {
                "Created (UTC)": row["created_at"],
                "Symbol": row["symbol"],
                "Signal": row["signal"],
                "Gate": "Allowed" if row["safety_allowed"] else "Blocked",
                "Reason": row["safety_reason"],
                "Paper order": row["order_status"],
            }
            for row in records
        ]
        st.dataframe(pd.DataFrame(safety_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No safety decisions have been recorded yet.")

    st.markdown("#### Independent scenario checks")
    if st.button("Run safety scenario suite", key="safety-center-suite"):
        results = run_safety_suite()
        run_id = save_safety_test_results(results, DB_PATH)
        st.session_state["last_safety_run_id"] = run_id
        st.success(f"Saved {sum(item['passed'] for item in results)} of {len(results)} passing scenarios.")
    tests = list_safety_test_results(DB_PATH, limit=30)
    if tests:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Scenario": row["test_name"],
                        "Expected": "Allow" if row["expected_allowed"] else "Block",
                        "Actual": "Allow" if row["actual_allowed"] else "Block",
                        "Result": "Pass" if row["passed"] else "Fail",
                        "Reason": row["reason"],
                    }
                    for row in tests
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_evidence_explorer() -> None:
    st.subheader("Evidence Explorer")
    records = list_decisions(DB_PATH, limit=1000)
    if not records:
        st.info("Save a decision to create an evidence record.")
        return
    st.dataframe(decision_table_rows(records), use_container_width=True, hide_index=True)
    options = {
        f"{row['created_at']} · {row['symbol']} · {row['signal']} · {row['id'][:8]}": row["id"]
        for row in records
    }
    label = st.selectbox("Inspect decision evidence", list(options))
    decision = get_decision(options[label], DB_PATH)
    if decision is None:
        st.error("That decision record is no longer available.")
        return
    st.markdown(f"#### {decision['symbol']} · {decision['signal']} · {decision['as_of_date']}")
    st.caption(f"Decision ID: {decision['id']} · Strategy: {decision['strategy_version']}")
    try:
        export_json = serialize_decision_evidence_json(decision["id"], DB_PATH)
        st.download_button(
            "Download JSON Evidence",
            data=export_json,
            file_name=f"aura_decision_{decision['id']}.json",
            mime="application/json",
            key=f"download-evidence-{decision['id']}",
        )
    except (KeyError, OSError, ValueError) as exc:
        st.error(f"Evidence export could not be prepared: {exc}")
    st.write(decision["explanation"])
    st.markdown("**Safety result**")
    show_safety(json.loads(decision["safety_json"]))
    st.markdown("**Recorded paper order**")
    st.write(f"{decision['order_status']} · quantity {decision['order_quantity']:g}")
    st.markdown("**Input source evidence**")
    st.write(f"File: {decision['source_name']} · SHA-256: `{decision['source_sha256']}`")
    st.markdown("**Original calculations**")
    st.json(json.loads(decision["calculations_json"]))
    with st.expander("Original replay inputs"):
        st.json(json.loads(decision["inputs_json"]))
    st.caption(f"Measured evidence write preparation: {decision['save_duration_ms']:.3f} ms.")


def render_historical_replay() -> None:
    st.subheader("Historical Replay")
    records = list_decisions(DB_PATH, limit=1000)
    if not records:
        st.info("Save a decision before replaying it.")
        return
    options = {
        f"{row['created_at']} · {row['symbol']} · {row['signal']} · {row['id'][:8]}": row["id"]
        for row in records
    }
    selected = st.selectbox("Decision to replay", list(options))
    decision_id = options[selected]
    decision = get_decision(decision_id, DB_PATH)
    if decision is None:
        st.error("That decision record is no longer available.")
        return
    st.write(decision["explanation"])
    st.caption(
        f"Saved signal: {decision['signal']} · strategy version: {decision['strategy_version']} "
        f"· source file: {decision['source_name']}"
    )
    if st.button("Rerun from saved inputs", type="primary"):
        try:
            result = replay_decision(decision_id, str(DB_PATH))
            st.session_state["last_replay"] = result
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Replay could not be completed: {exc}")
    replay = st.session_state.get("last_replay")
    if replay and replay["decision"]["id"] == decision_id:
        if replay.get("exact_match"):
            st.success("Exact replay match: the signal, calculations, explanation, safety result, and version match.")
        else:
            st.warning("Replay differences or missing evidence were found.")
        if replay.get("missing_evidence"):
            st.error("Missing evidence: " + ", ".join(replay["missing_evidence"]))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Check": check["name"],
                        "Result": "Match" if check["passed"] else "Difference",
                        "Original": str(check["original"]),
                        "Replayed": str(check["replayed"]),
                    }
                    for check in replay["checks"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        if replay.get("replayed"):
            with st.expander("Replay calculation details"):
                st.json(replay["replayed"]["calculations"])
    previous = list_replay_attempts(DB_PATH, limit=20)
    if previous:
        st.markdown("#### Recent replay attempts")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Created (UTC)": row["created_at"],
                        "Symbol": row["symbol"],
                        "Original signal": row["signal"],
                        "Result": "Exact match" if row["exact_match"] else "Differences",
                        "Passed checks": f"{row['passed_checks']}/{row['total_checks']}",
                    }
                    for row in previous
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_evaluation() -> None:
    st.subheader("Evaluation")
    st.write("These measurements come from decisions, replay attempts, and safety scenarios actually saved in SQLite.")
    if st.button("Run and save safety-test results"):
        results = run_safety_suite()
        save_safety_test_results(results, DB_PATH)
        st.success(
            f"Safety suite: {sum(result['passed'] for result in results)}/{len(results)} scenarios passed."
        )

    metrics = calculate_metrics(str(DB_PATH))
    if metrics["decision_count"] == 0:
        st.info("No decision evidence is recorded yet. Save a decision to begin measuring completeness and write overhead.")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Evidence completeness", fmt_percent(metrics["evidence_completeness"]))
    metric_cols[1].metric("Replay accuracy", fmt_percent(metrics["replay_accuracy"]))
    metric_cols[2].metric("Safety-test accuracy", fmt_percent(metrics["safety_test_accuracy"]))
    metric_cols[3].metric("Mean evidence write prep", fmt_ms(metrics["overhead_mean_ms"]))
    st.markdown("#### Measurement details")
    st.write(
        f"- Evidence completeness: {metrics['evidence_present_fields']}/{metrics['evidence_possible_fields']} "
        "required evidence fields present across saved decisions.\n"
        f"- Replay accuracy: {metrics['replay_count']} replay attempts; an attempt is accurate only if "
        "all recorded comparisons match.\n"
        f"- Safety-test accuracy: {metrics['safety_test_count']} scenario outcomes saved; pass rate is "
        "actual gate output compared with each scenario's expected allow/block result.\n"
        f"- Evidence write preparation: mean {fmt_ms(metrics['overhead_mean_ms'])}, "
        f"median {fmt_ms(metrics['overhead_median_ms'])}, "
        f"95th percentile {fmt_ms(metrics['overhead_p95_ms'])}. "
        "This measures local serialization, safety evaluation, and SQLite insert preparation; it is not broker or network latency."
    )
    recent_replays = list_replay_attempts(DB_PATH, limit=30)
    recent_tests = list_safety_test_results(DB_PATH, limit=30)
    if recent_replays:
        st.markdown("#### Replay measurements")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Created (UTC)": item["created_at"],
                        "Symbol": item["symbol"],
                        "Signal": item["signal"],
                        "Exact match": bool(item["exact_match"]),
                        "Checks passed": f"{item['passed_checks']}/{item['total_checks']}",
                    }
                    for item in recent_replays
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    if recent_tests:
        st.markdown("#### Safety-test measurements")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Created (UTC)": item["created_at"],
                        "Scenario": item["test_name"],
                        "Expected": "Allow" if item["expected_allowed"] else "Block",
                        "Actual": "Allow" if item["actual_allowed"] else "Block",
                        "Passed": bool(item["passed"]),
                    }
                    for item in recent_tests
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


renderers = {
    "Overview": render_overview,
    "Market Charts": render_market_charts,
    "Decision Explanations": render_decision_explanations,
    "Safety Center": render_safety_center,
    "Evidence Explorer": render_evidence_explorer,
    "Historical Replay": render_historical_replay,
    "Evaluation": render_evaluation,
}
renderers[page]()
