"""Versioned, explainable 20-day/50-day moving-average crossover strategy."""

from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd


STRATEGY_VERSION = "sma-crossover-1.0"
FAST_WINDOW = 20
SLOW_WINDOW = 50
MINIMUM_HISTORY = SLOW_WINDOW + 1


class StrategyInputError(ValueError):
    """Raised when there is not enough valid evidence to evaluate a signal."""


def analyze_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the latest row in a date/close history snapshot."""
    if len(history) < MINIMUM_HISTORY:
        raise StrategyInputError(
            f"At least {MINIMUM_HISTORY} closing prices are required to compare "
            "today's 50-day average with yesterday's."
        )

    frame = pd.DataFrame(history)
    if not {"date", "close"}.issubset(frame.columns):
        raise StrategyInputError("Replay evidence must include date and close for every row.")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date")
    if len(frame) < MINIMUM_HISTORY or (frame["close"] <= 0).any():
        raise StrategyInputError("Replay history contains invalid or insufficient prices.")
    if frame["date"].duplicated().any():
        raise StrategyInputError("Replay history contains duplicate dates.")

    frame["sma20"] = frame["close"].rolling(FAST_WINDOW, min_periods=FAST_WINDOW).mean()
    frame["sma50"] = frame["close"].rolling(SLOW_WINDOW, min_periods=SLOW_WINDOW).mean()
    previous = frame.iloc[-2]
    current = frame.iloc[-1]
    values = [
        previous["sma20"],
        previous["sma50"],
        current["sma20"],
        current["sma50"],
        current["close"],
    ]
    if not all(isfinite(float(value)) for value in values):
        raise StrategyInputError("Moving averages could not be calculated from this history.")

    if previous["sma20"] <= previous["sma50"] and current["sma20"] > current["sma50"]:
        signal = "BUY"
        crossover = "upward"
        rule = "The 20-day SMA crossed from at-or-below the 50-day SMA to above it."
    elif previous["sma20"] >= previous["sma50"] and current["sma20"] < current["sma50"]:
        signal = "SELL"
        crossover = "downward"
        rule = "The 20-day SMA crossed from at-or-above the 50-day SMA to below it."
    else:
        signal = "HOLD"
        crossover = "none"
        rule = "No 20-day/50-day crossover occurred between the prior and current close."

    calculations = {
        "as_of_date": current["date"].date().isoformat(),
        "close": round(float(current["close"]), 8),
        "previous_sma20": round(float(previous["sma20"]), 8),
        "previous_sma50": round(float(previous["sma50"]), 8),
        "sma20": round(float(current["sma20"]), 8),
        "sma50": round(float(current["sma50"]), 8),
        "crossover": crossover,
        "history_rows": int(len(frame)),
        "fast_window": FAST_WINDOW,
        "slow_window": SLOW_WINDOW,
    }
    explanation = (
        f"{signal} on {calculations['as_of_date']}. {rule} "
        f"Prior 20-day SMA: {calculations['previous_sma20']:.4f}; "
        f"prior 50-day SMA: {calculations['previous_sma50']:.4f}. "
        f"Current 20-day SMA: {calculations['sma20']:.4f}; "
        f"current 50-day SMA: {calculations['sma50']:.4f}. "
        f"Closing price: {calculations['close']:.4f}."
    )
    return {
        "signal": signal,
        "calculations": calculations,
        "explanation": explanation,
        "strategy_version": STRATEGY_VERSION,
    }


def run_strategy(data: pd.DataFrame, symbol: str, as_of: date | str) -> dict[str, Any]:
    """Evaluate one symbol at a selected date and preserve only its original inputs."""
    date_value = pd.Timestamp(as_of).normalize()
    selected = data.loc[
        (data["symbol"].astype(str).str.upper() == symbol.upper())
        & (pd.to_datetime(data["date"]).dt.normalize() <= date_value),
        ["date", "close"],
    ].copy()
    selected = selected.sort_values("date")
    if selected.empty:
        raise StrategyInputError(f"No prices were found for {symbol} on or before {date_value.date()}.")
    history = [
        {"date": pd.Timestamp(row.date).date().isoformat(), "close": float(row.close)}
        for row in selected.itertuples(index=False)
    ]
    result = analyze_history(history)
    result["price_history"] = history
    result["symbol"] = symbol.upper()
    result["as_of_date"] = result["calculations"]["as_of_date"]
    return result


def chart_data(data: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Return one symbol's prices and transparent moving averages for charting."""
    frame = data.loc[data["symbol"].astype(str).str.upper() == symbol.upper()].copy()
    frame = frame.sort_values("date")
    frame["sma20"] = frame["close"].rolling(FAST_WINDOW, min_periods=FAST_WINDOW).mean()
    frame["sma50"] = frame["close"].rolling(SLOW_WINDOW, min_periods=SLOW_WINDOW).mean()
    return frame
