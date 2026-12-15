"""CSV loading and validation for historical market prices."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import pandas as pd


MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class DataValidationError(ValueError):
    """Raised when a market-data CSV cannot be safely used."""


@dataclass(frozen=True)
class MarketDataset:
    data: pd.DataFrame
    source_name: str
    source_sha256: str


def load_csv_bytes(content: bytes, source_name: str = "uploaded.csv") -> MarketDataset:
    """Parse a CSV into canonical date/symbol/close columns and validate it."""
    if not content:
        raise DataValidationError("The CSV is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DataValidationError("CSV files must be 10 MB or smaller.")

    try:
        raw = pd.read_csv(BytesIO(content))
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataValidationError(f"Could not read this CSV: {exc}") from exc
    if raw.empty:
        raise DataValidationError("The CSV has headers but no data rows.")

    def normalize_column(value: object) -> str:
        return " ".join(str(value).strip().lower().replace("_", " ").split())

    normalized = {normalize_column(column): column for column in raw.columns}
    date_column = next(
        (normalized[name] for name in ("date", "trading date", "timestamp") if name in normalized),
        None,
    )
    close_column = next(
        (
            normalized[name]
            for name in ("close", "adjusted close", "adj close", "adjclose")
            if name in normalized
        ),
        None,
    )
    symbol_column = next(
        (normalized[name] for name in ("symbol", "ticker", "asset") if name in normalized),
        None,
    )
    volume_column = next(
        (normalized[name] for name in ("volume", "vol") if name in normalized),
        None,
    )
    missing = []
    if date_column is None:
        missing.append("date")
    if close_column is None:
        missing.append("close")
    if missing:
        raise DataValidationError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Required headers are Date and Close; Symbol is optional."
        )

    data = pd.DataFrame()
    data["date"] = pd.to_datetime(raw[date_column], errors="coerce", format="mixed")
    if getattr(data["date"].dt, "tz", None) is not None:
        data["date"] = data["date"].dt.tz_convert(None)
    data["date"] = data["date"].dt.normalize()
    data["close"] = pd.to_numeric(raw[close_column], errors="coerce")
    data["symbol"] = (
        raw[symbol_column].astype("string").str.strip().str.upper()
        if symbol_column is not None
        else "SAMPLE"
    )
    invalid_volume = pd.Series(False, index=data.index)
    if volume_column is not None:
        volume_text = raw[volume_column].astype("string").str.strip()
        missing_volume = volume_text.isna() | volume_text.eq("").fillna(False)
        volume = pd.to_numeric(
            volume_text.mask(missing_volume),
            errors="coerce",
        )
        invalid_volume = (~missing_volume & volume.isna()) | (
            volume.notna()
            & (
                ~volume.map(
                    lambda value: isfinite(value) if pd.notna(value) else True
                )
                | (volume < 0)
            )
        )
        data["volume"] = volume

    invalid_date = data["date"].isna()
    invalid_symbol = data["symbol"].isna() | data["symbol"].eq("")
    invalid_close = (
        data["close"].isna()
        | ~data["close"].map(isfinite)
        | (data["close"] <= 0)
    )
    invalid_rows = invalid_date | invalid_symbol | invalid_close
    if invalid_rows.any():
        row_numbers = (data.index[invalid_rows] + 2).tolist()[:8]
        raise DataValidationError(
            "Invalid date, symbol, or positive finite closing-price value on CSV row(s): "
            + ", ".join(str(row) for row in row_numbers)
            + (", …" if int(invalid_rows.sum()) > 8 else "")
        )

    if invalid_volume.any():
        row_numbers = (data.index[invalid_volume] + 2).tolist()[:8]
        raise DataValidationError(
            "Invalid volume value on CSV row(s): "
            + ", ".join(str(row) for row in row_numbers)
            + (", …" if int(invalid_volume.sum()) > 8 else "")
        )

    data["close"] = data["close"].astype(float)
    if data.duplicated(["symbol", "date"]).any():
        duplicate_rows = data.loc[
            data.duplicated(["symbol", "date"], keep=False), ["symbol", "date"]
        ].head(6)
        examples = ", ".join(
            f"{row.symbol} on {row.date:%Y-%m-%d}" for row in duplicate_rows.itertuples()
        )
        raise DataValidationError(f"Duplicate symbol/date rows are not allowed: {examples}.")

    data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
    return MarketDataset(
        data=data,
        source_name=Path(source_name).name,
        source_sha256=sha256(content).hexdigest(),
    )
