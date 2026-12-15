"""Create AURA's clearly labeled, deterministic synthetic demo CSV."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    output = Path("data/SAMPLE_SYNTHETIC_DEMO_NOT_LIVE.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(27)
    dates = pd.bdate_range("2024-01-02", periods=180)
    returns = np.r_[
        np.full(55, -0.0018),
        np.full(45, 0.0032),
        np.full(38, -0.0030),
        np.full(42, 0.0027),
    ]
    returns = returns[: len(dates)] + rng.normal(0, 0.004, len(dates))
    closes = 100 * np.cumprod(1 + returns)
    volumes = rng.integers(650_000, 2_400_000, len(dates))
    pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Symbol": "AURA-DEMO",
            "Close": np.round(closes, 2),
            "Volume": volumes,
        }
    ).to_csv(output, index=False)
    print(f"Wrote {len(dates)} synthetic demonstration rows to {output}")


if __name__ == "__main__":
    main()
